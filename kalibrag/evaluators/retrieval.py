"""Deterministic retrieval ranking and chunk-utilization evaluator.

Purpose:
    Computes ``precision_at_k``, ``recall_at_k``, ``mrr``, ``ndcg_at_k``, and ``chunk_utilization`` without LLM calls.
Inputs / Outputs:
    Evaluates retrieved context lists and metadata relevance ground truth; returns bounded float scores.
Architecture Fit:
    Built-in ``retrieval`` track evaluator registered at package import time.
"""

from __future__ import annotations

import math
import re
from typing import Any, Optional, Sequence

from kalibrag.contracts.evaluator import BaseEvaluator
from kalibrag.contracts.judge_backend import BaseJudgeBackend


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def _lexical_overlap(a: str, b: str) -> float:
    """Jaccard word overlap — a cheap, honest heuristic, not a semantic
    measure. Good enough to flag 'this chunk shares essentially no
    vocabulary with the output', not precise enough to claim more than that."""
    words_a, words_b = _words(a), _words(b)
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def _matches_relevant_token(context_item: str, rel: str) -> bool:
    """Match `rel` with identifier-safe lookarounds so punctuation and hyphenated tokens match accurately."""
    if not rel:
        return False
    prefix = r"(?<![\w-])" if (rel[0].isalnum() or rel[0] in "_-") else ""
    suffix = r"(?![\w-])" if (rel[-1].isalnum() or rel[-1] in "_-") else ""
    return re.search(f"{prefix}{re.escape(rel)}{suffix}", context_item) is not None


_METADATA_ID_FIELDS = (
    "chunkId",
    "chunk_id",
    "doc_id",
    "id",
    "source",
    "url",
    "path",
    "heading_path",
)
_EXPLICIT_METADATA_ID_FIELDS = ("chunkId", "chunk_id", "doc_id", "id")


def _extract_metadata_ids(meta: dict[str, Any], relevant: Sequence[str]) -> list[str]:
    """Extract matching relevant IDs or explicit chunk identifiers from aligned context metadata."""
    matched: list[str] = []
    for field in _METADATA_ID_FIELDS:
        val = meta.get(field)
        if val is None:
            continue
        val_str = str(val)
        for rel in relevant:
            if rel in matched:
                continue
            if val_str == rel or _matches_relevant_token(val_str, rel):
                matched.append(rel)
    if matched:
        return matched

    for field in _EXPLICIT_METADATA_ID_FIELDS:
        val = meta.get(field)
        if val is not None and str(val).strip():
            return [str(val).strip()]
    return []


def _extract_chunk_ids(context_item: str, relevant: Sequence[str]) -> list[str]:
    """Extracts explicit chunk identifiers from a retrieved context entry in deterministic order.

    Handles GraphRAG provenance formats:
    - '[graph] ... [chunk: chunk_id]'
    - '[retrieved] ... [chunk_id]'
    - Direct chunk ID string matching relevant ground truth.
    """
    relevant_set = set(relevant)
    if context_item in relevant_set:
        return [context_item]

    # Pattern 1: explicit graph/vector citation marker like [chunk: <id>]
    cids = re.findall(r"\[chunk:\s*([a-zA-Z0-9_\-\.]+)\]", context_item)
    if cids:
        if any(cid in relevant_set for cid in cids):
            return cids
        found = [rel for rel in relevant if _matches_relevant_token(context_item, rel)]
        if found:
            return found
        return cids

    # Pattern 2: bracketed chunk ID [chunk_...]
    bracketed = re.findall(r"\[([a-zA-Z0-9_\-\.]+)\]", context_item)
    valid_bracketed = [
        cid for cid in bracketed
        if cid in relevant_set or cid.startswith("chunk_") or cid.startswith("doc_")
    ]
    if valid_bracketed:
        return valid_bracketed

    # Pattern 3: deterministic match on known relevant identifiers without broken \b on punctuation
    found = [rel for rel in relevant if _matches_relevant_token(context_item, rel)]
    if found:
        return found

    # Pattern 4: the item itself is an identifier or standalone string
    return [context_item]


class RetrievalEvaluator(BaseEvaluator):
    """Deterministic retrieval-quality metrics. No LLM calls, no dependencies.

    precision_at_k, recall_at_k, mrr, and ndcg_at_k require ground truth: each dataset
    example's `metadata.relevant_chunks` — a list of strings that must
    EXACTLY match entries in `context` to count as relevant.

    chunk_utilization needs no ground truth — it's a lexical-overlap
    heuristic between each retrieved chunk and the final output.
    """

    ALL_METRICS = ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k", "chunk_utilization")

    METRIC_DESCRIPTIONS = {
        "precision_at_k": (
            "Fraction of retrieved chunks (top-K) that are in metadata.relevant_chunks "
            "(exact string match). Requires ground truth in the dataset."
        ),
        "recall_at_k": (
            "Fraction of all relevant chunks that were retrieved in top-K. "
            "Requires metadata.relevant_chunks in the dataset."
        ),
        "mrr": (
            "1 / rank of the first relevant chunk in the retrieved list (0 if none found). "
            "Requires metadata.relevant_chunks in the dataset."
        ),
        "ndcg_at_k": (
            "Normalized Discounted Cumulative Gain at rank K. Computes position-discounted "
            "relevance gain normalized by ideal DCG. Supports binary or graded relevance."
        ),
        "chunk_utilization": (
            "Heuristic: fraction of retrieved chunks with meaningful word-overlap with the "
            "output — an approximation of whether the generator used what was retrieved, "
            "not a precise measure. Needs no ground truth."
        ),
    }

    def __init__(
        self,
        judge: Optional[BaseJudgeBackend] = None,  # unused — this evaluator is fully deterministic
        metrics: Optional[list[str]] = None,
        k: Optional[int] = None,
        chunk_utilization_threshold: float = 0.15,
    ) -> None:
        self.metrics = metrics or list(self.ALL_METRICS)
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k <= 0):
            raise ValueError(f"RetrievalEvaluator k must be a positive integer or None; got {k!r}")
        self.k = k
        self.chunk_utilization_threshold = chunk_utilization_threshold

    def evaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        context = context or []
        scores: dict[str, float] = {}

        ranking_metrics = {"precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"} & set(self.metrics)
        if ranking_metrics:
            meta_dict = metadata or {}
            graded_scores = {
                str(key): float(value)
                for key, value in dict(meta_dict.get("relevance_scores") or {}).items()
            }
            if any(not math.isfinite(v) or v < 0 for v in graded_scores.values()):
                raise ValueError("Relevance grades must be finite and non-negative")
            raw_relevant = list(
                meta_dict.get("relevant_chunks", []) or meta_dict.get("gold_chunk_ids", [])
            )
            relevant_list: list[str] = list(dict.fromkeys([str(r) for r in raw_relevant]))
            if not relevant_list and graded_scores:
                relevant_list = [str(k) for k, v in graded_scores.items() if float(v) > 0.0]
            relevant_set = set(relevant_list)

            if relevant_set or (graded_scores and "ndcg_at_k" in self.metrics):
                match_vocab = list(
                    dict.fromkeys(relevant_list + [str(k) for k in graded_scores.keys()])
                )
                raw_ctx_meta = meta_dict.get("context_metadata")
                ctx_meta_list = raw_ctx_meta if isinstance(raw_ctx_meta, list) else []

                # Slice per-chunk positions to [:k] BEFORE deduplicating so rank k+1 never
                # shifts into top-k and multi-citation chunks cannot push lower ranks out of k.
                eval_contexts = context[: self.k] if self.k is not None else context
                ranked_ids: list[str] = []
                seen_ids: set[str] = set()
                for idx, c in enumerate(eval_contexts):
                    item_meta = ctx_meta_list[idx] if idx < len(ctx_meta_list) else None
                    meta_ids = (
                        _extract_metadata_ids(item_meta, match_vocab)
                        if isinstance(item_meta, dict)
                        else []
                    )
                    if meta_ids:
                        chosen_id = meta_ids[0]
                    else:
                        extracted = _extract_chunk_ids(c, match_vocab)
                        chosen_id = next(
                            (cid for cid in extracted if cid in relevant_set or cid in graded_scores),
                            extracted[0] if extracted else c,
                        )
                    if chosen_id in seen_ids:
                        ranked_ids.append(f"__dup__:{idx}:{chosen_id}")
                    else:
                        seen_ids.add(chosen_id)
                        ranked_ids.append(chosen_id)

                retrieved_at_k = ranked_ids
                hits_at_k = [cid for cid in retrieved_at_k if cid in relevant_set]

                if relevant_set:
                    if "precision_at_k" in self.metrics:
                        scores["precision_at_k"] = len(hits_at_k) / len(retrieved_at_k) if retrieved_at_k else 0.0
                    if "recall_at_k" in self.metrics:
                        scores["recall_at_k"] = len(hits_at_k) / len(relevant_set)
                    if "mrr" in self.metrics:
                        rank = next(
                            (i + 1 for i, cid in enumerate(retrieved_at_k) if cid in hits_at_k), None
                        )
                        scores["mrr"] = (1.0 / rank) if rank else 0.0

                if "ndcg_at_k" in self.metrics:
                    dcg = 0.0
                    for i, cid in enumerate(retrieved_at_k):
                        rel = float(graded_scores.get(cid, 1.0 if cid in relevant_set else 0.0))
                        dcg += (2.0 ** rel - 1.0) / math.log2(i + 2)
                    all_graded_map = {str(cid): float(v) for cid, v in graded_scores.items()}
                    for cid in relevant_set:
                        all_graded_map.setdefault(cid, 1.0)
                    ideal_sorted = sorted(all_graded_map.values(), reverse=True)
                    ideal_rels = ideal_sorted[: self.k] if self.k is not None else ideal_sorted
                    idcg = sum((2.0 ** rel - 1.0) / math.log2(i + 2) for i, rel in enumerate(ideal_rels))
                    scores["ndcg_at_k"] = min(1.0, (dcg / idcg) if idcg > 0 else 0.0)
            # no relevant_chunks in metadata -> silently skip these ranking metrics,
            # not an error: most datasets won't have ranked ground truth on day one

        if "chunk_utilization" in self.metrics and context:
            used = sum(
                1 for c in context if _lexical_overlap(c, output) >= self.chunk_utilization_threshold
            )
            scores["chunk_utilization"] = used / len(context)

        return scores
