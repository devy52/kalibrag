"""Multi-judge ensemble backend and inter-annotator agreement statistics (Cohen's kappa & Krippendorff's alpha).

Purpose:
    Combines multiple heterogeneous LLM judges (e.g., Nemotron-120B, GPT-OSS-120B, Qwen-3.6-Plus)
    under configurable aggregation rules (`mean`, `median`, `majority_vote`, `weighted`) and
    computes publication-grade inter-rater agreement metrics across evaluated items.
"""

from __future__ import annotations

import asyncio
import math
import statistics
import threading
from typing import Any, Optional, Sequence

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.judges.litellm_judge import LiteLLMJudge

VALID_ENSEMBLE_AGGREGATIONS = ("mean", "median", "majority_vote", "weighted")


def compute_cohens_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Compute Cohen's kappa coefficient for two categorical/binary rater sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError(f"Rater sequences must have equal length; got {len(labels_a)} and {len(labels_b)}")
    n = len(labels_a)
    if n == 0:
        return 1.0

    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    categories = set(labels_a) | set(labels_b)
    expected = 0.0
    for cat in categories:
        pa = sum(1 for a in labels_a if a == cat) / n
        pb = sum(1 for b in labels_b if b == cat) / n
        expected += pa * pb

    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(1.0 - observed) < 1e-12 else 0.0
    return round((observed - expected) / (1.0 - expected), 4)


def compute_krippendorffs_alpha(
    ratings_per_item: Sequence[Sequence[float]],
    level: str = "nominal",
) -> float:
    """Compute multi-rater Krippendorff's alpha for `nominal` (categorical/binary) or `interval` (continuous) data.

    Args:
        ratings_per_item: Sequence of items, where each item is a sequence of rater values `[r_1, r_2, ...]`.
        level: `"nominal"` (exact match vs mismatch) or `"interval"` (squared difference `(v - v')^2`).
    """
    if level not in ("nominal", "interval"):
        raise ValueError(f"level must be 'nominal' or 'interval'; got {level!r}")

    valid_items = [list(item) for item in ratings_per_item if len(item) >= 2]
    if not valid_items:
        return 1.0

    def _delta_sq(v1: float, v2: float) -> float:
        if level == "nominal":
            return 0.0 if v1 == v2 else 1.0
        diff = float(v1) - float(v2)
        return diff * diff

    pooled: list[float] = []
    within_unit_sum = 0.0
    for unit in valid_items:
        m_u = len(unit)
        pooled.extend(unit)
        unit_pair_diff = 0.0
        for i in range(m_u):
            for j in range(m_u):
                if i != j:
                    unit_pair_diff += _delta_sq(unit[i], unit[j])
        within_unit_sum += unit_pair_diff / (m_u - 1)

    total_n = len(pooled)
    if total_n <= 1:
        return 1.0

    d_observed = within_unit_sum / total_n

    total_pair_diff = 0.0
    for i in range(total_n):
        for j in range(total_n):
            if i != j:
                total_pair_diff += _delta_sq(pooled[i], pooled[j])
    d_expected = total_pair_diff / (total_n * (total_n - 1))

    if abs(d_expected) < 1e-12:
        return 1.0 if abs(d_observed) < 1e-12 else 0.0
    return round(1.0 - (d_observed / d_expected), 4)


class EnsembleJudge(BaseJudgeBackend):
    """Multi-LLM judge ensemble with configurable aggregation and inter-annotator agreement tracking."""

    def __init__(
        self,
        model: str = "ensemble",
        models: Optional[list[str]] = None,
        judges: Optional[list[BaseJudgeBackend]] = None,
        aggregation: str = "mean",
        weights: Optional[list[float]] = None,
        threshold: float = 0.5,
        **judge_kwargs: Any,
    ) -> None:
        if aggregation not in VALID_ENSEMBLE_AGGREGATIONS:
            raise ValueError(
                f"aggregation must be one of {VALID_ENSEMBLE_AGGREGATIONS}; got {aggregation!r}"
            )
        self.model = model
        self.aggregation = aggregation
        if isinstance(threshold, bool):
            raise ValueError(f"threshold must be a finite float in [0.0, 1.0]; got {threshold!r}")
        try:
            threshold_val = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"threshold must be numeric; got {threshold!r}") from exc
        if not math.isfinite(threshold_val) or not (0.0 <= threshold_val <= 1.0):
            raise ValueError(f"threshold must be a finite float in [0.0, 1.0]; got {threshold!r}")
        self.threshold = threshold_val
        self.judge_kwargs = judge_kwargs

        if judges is not None:
            if len(judges) == 0:
                raise ValueError("judges list cannot be empty")
            self.judges = list(judges)
            self.member_names = [
                getattr(j, "model", f"judge_{idx}") for idx, j in enumerate(self.judges)
            ]
        else:
            if models is not None:
                model_list = [m.strip() for m in models if isinstance(m, str) and m.strip()]
            else:
                model_list = [m.strip() for m in model.split(",") if m.strip()] if "," in model else ([model] if model else [])
            if not model_list:
                raise ValueError("EnsembleJudge requires at least one model in `models` or `judges`.")
            self.judges = [LiteLLMJudge(model=m, **judge_kwargs) for m in model_list]
            self.member_names = list(model_list)

        if weights is not None:
            if len(weights) != len(self.judges):
                raise ValueError("weights must match number of judges and have positive sum")
            validated_weights: list[float] = []
            for w in weights:
                if isinstance(w, bool):
                    raise ValueError(f"weights must be non-negative finite numbers; got {w!r}")
                try:
                    w_val = float(w)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"weights must be non-negative finite numbers; got {w!r}") from exc
                if not math.isfinite(w_val) or w_val < 0.0:
                    raise ValueError(f"weights must be non-negative finite numbers; got {w!r}")
                validated_weights.append(w_val)
            total_w = sum(validated_weights)
            if total_w <= 0.0:
                raise ValueError("weights must match number of judges and have positive sum")
            self.weights = [w / total_w for w in validated_weights]
        else:
            self.weights = [1.0 / len(self.judges)] * len(self.judges)

        self._lock = threading.Lock()
        self.score_history: list[list[float]] = []
        self.verdict_history: list[list[int]] = []

    @property
    def cache_fingerprint(self) -> dict[str, Any]:
        from kalibrag.judges.litellm_judge import (
            _NON_SEMANTIC_CACHE_KEYS,
            _is_sensitive_config_key,
            _redact_secret_value,
        )

        sanitized_members: list[Any] = []
        for j in self.judges:
            mfp = getattr(j, "cache_fingerprint", j.__class__.__name__)
            if isinstance(mfp, dict):
                sanitized_members.append(
                    {
                        k: _redact_secret_value(v)
                        for k, v in mfp.items()
                        if not _is_sensitive_config_key(str(k))
                        and str(k).lower() not in _NON_SEMANTIC_CACHE_KEYS
                    }
                )
            else:
                sanitized_members.append(mfp)

        return {
            "ensemble_class": self.__class__.__name__,
            "members": self.member_names,
            "member_fingerprints": sanitized_members,
            "aggregation": self.aggregation,
            "weights": [round(w, 6) for w in self.weights],
            "threshold": self.threshold,
            **{
                k: _redact_secret_value(v)
                for k, v in self.judge_kwargs.items()
                if not _is_sensitive_config_key(str(k))
                and str(k).lower() not in _NON_SEMANTIC_CACHE_KEYS
            },
        }

    def record_cached_proof(self, proof: Any) -> None:
        """Replay per-member scores from a cached ensemble proof into agreement history."""
        if not isinstance(proof, dict):
            return
        ens = proof.get("ensemble")
        if not isinstance(ens, dict):
            return
        ordered_scores = ens.get("ordered_member_scores")
        if isinstance(ordered_scores, list) and len(ordered_scores) == len(self.judges):
            scores = [float(s) for s in ordered_scores]
        else:
            raw_map = ens.get("member_scores")
            if not isinstance(raw_map, dict) or len(raw_map) != len(self.judges):
                return
            scores = [
                float(
                    raw_map.get(
                        f"{name}#{idx}" if self.member_names.count(name) > 1 else name,
                        0.0,
                    )
                )
                for idx, name in enumerate(self.member_names)
            ]
        ordered_verdicts = ens.get("ordered_member_verdicts")
        if isinstance(ordered_verdicts, list) and len(ordered_verdicts) == len(self.judges):
            verdicts = [int(v) for v in ordered_verdicts]
        else:
            verdicts = [1 if s >= self.threshold else 0 for s in scores]
        with self._lock:
            self.score_history.append(scores)
            self.verdict_history.append(verdicts)

    @staticmethod
    def _extract_member_claim_rates(proof: dict[str, Any]) -> Optional[tuple[float, float, float]]:
        """Extract `(claim_support_ratio, contradiction_rate, ungrounded_rate)` from a member proof."""
        if not isinstance(proof, dict):
            return None
        total = proof.get("total_claims")
        if isinstance(total, int) and total > 0:
            supported = int(proof.get("supported_claims", 0))
            contradicted = int(proof.get("contradicted_claims", 0))
            ungrounded = int(proof.get("ungrounded_claims", max(0, total - supported - contradicted)))
            return (supported / total, contradicted / total, ungrounded / total)
        claims = proof.get("claims")
        if isinstance(claims, list) and claims:
            sup = 0
            con = 0
            tot = 0
            for c in claims:
                if not isinstance(c, dict):
                    continue
                tot += 1
                v = str(c.get("verdict", "")).strip().upper()
                if v == "CONTRADICTED":
                    con += 1
                elif v == "SUPPORTED" or (
                    v == "UNGROUNDED" and LiteLLMJudge._is_meta_abstention_claim(str(c.get("claim", "")))
                ):
                    sup += 1
            if tot > 0:
                return (sup / tot, con / tot, (tot - sup - con) / tot)
        return None

    @staticmethod
    def _is_extraction_only_proof(member_results: list[tuple[float, dict[str, Any]]]) -> bool:
        """Return True for Stage-1 decoupled extraction calls (claims present, zero verdicts, no score)."""
        if not member_results:
            return False
        for _, p in member_results:
            if not isinstance(p, dict) or "score" in p:
                return False
            claims = p.get("claims")
            if not isinstance(claims, list) or not claims:
                return False
            if any(isinstance(c, dict) and c.get("verdict") for c in claims):
                return False
        return True

    def _aggregate_member_results(
        self, member_results: list[tuple[float, dict[str, Any]]]
    ) -> tuple[float, dict[str, Any]]:
        scores = [float(s) for s, _ in member_results]
        verdicts = [1 if s >= self.threshold else 0 for s in scores]

        if not self._is_extraction_only_proof(member_results):
            with self._lock:
                self.score_history.append(scores)
                self.verdict_history.append(verdicts)

        if self.aggregation == "median":
            agg_score = float(statistics.median(scores))
        elif self.aggregation == "weighted":
            agg_score = sum(w * s for w, s in zip(self.weights, scores))
        elif self.aggregation == "majority_vote":
            pos_votes = sum(verdicts)
            neg_votes = len(verdicts) - pos_votes
            if pos_votes > neg_votes:
                matching = [s for s, v in zip(scores, verdicts) if v == 1]
                agg_score = sum(matching) / len(matching)
            elif neg_votes > pos_votes:
                matching = [s for s, v in zip(scores, verdicts) if v == 0]
                agg_score = sum(matching) / len(matching)
            else:
                agg_score = sum(scores) / len(scores)
        else:  # "mean"
            agg_score = sum(scores) / len(scores)

        agg_score = round(agg_score, 4)
        maj_verdict = 1 if sum(verdicts) >= (len(verdicts) / 2.0) else 0
        agree_count = sum(1 for v in verdicts if v == maj_verdict)
        agreement_ratio = round(agree_count / len(verdicts), 4)

        merged_claims = member_results[0][1].get("claims", []) if member_results else []
        member_rates = [self._extract_member_claim_rates(p) for _, p in member_results]
        valid_rates = [r for r in member_rates if r is not None]
        proof: dict[str, Any] = {
            "score": agg_score,
            "claims": merged_claims,
            "ensemble": {
                "aggregation": self.aggregation,
                "ordered_member_scores": [round(s, 4) for s in scores],
                "ordered_member_verdicts": verdicts,
                "member_scores": {
                    f"{name}#{idx}" if self.member_names.count(name) > 1 else name: round(s, 4)
                    for idx, (name, s) in enumerate(zip(self.member_names, scores))
                },
                "member_verdicts": {
                    f"{name}#{idx}" if self.member_names.count(name) > 1 else name: v
                    for idx, (name, v) in enumerate(zip(self.member_names, verdicts))
                },
                "member_claim_support_ratios": [round(r[0], 4) for r in valid_rates],
                "member_contradiction_rates": [round(r[1], 4) for r in valid_rates],
                "member_ungrounded_rates": [round(r[2], 4) for r in valid_rates],
                "unanimous": len(set(verdicts)) == 1,
                "agreement_ratio": agreement_ratio,
                "score_std": round(statistics.pstdev(scores), 4) if len(scores) > 1 else 0.0,
                "member_proofs": [p for _, p in member_results],
            },
        }
        if any(isinstance(p, dict) and p.get("salvaged_from_truncated_json") for _, p in member_results):
            proof["salvaged_from_truncated_json"] = True
        return agg_score, proof

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        results = [j.score_with_proof(prompt) for j in self.judges]
        return self._aggregate_member_results(results)

    async def ascore_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        results = list(await asyncio.gather(*(j.ascore_with_proof(prompt) for j in self.judges)))
        return self._aggregate_member_results(results)

    def score(self, prompt: str) -> float:
        s, _ = self.score_with_proof(prompt)
        return s

    async def ascore(self, prompt: str) -> float:
        s, _ = await self.ascore_with_proof(prompt)
        return s

    def agreement_summary(self) -> dict[str, Any]:
        """Compute dataset-level pairwise Cohen's kappa and multi-rater Krippendorff's alpha."""
        with self._lock:
            s_hist = [list(row) for row in self.score_history]
            v_hist = [list(row) for row in self.verdict_history]

        num_judges = len(self.judges)
        if not s_hist or num_judges < 2:
            return {
                "num_items": len(s_hist),
                "num_judges": num_judges,
                "krippendorff_alpha_nominal": 1.0,
                "krippendorff_alpha_interval": 1.0,
                "pairwise_cohens_kappa": {},
            }

        display_names = [
            f"{name}#{idx}" if self.member_names.count(name) > 1 else name
            for idx, name in enumerate(self.member_names)
        ]
        pairwise_kappa: dict[str, float] = {}
        for i in range(num_judges):
            for j in range(i + 1, num_judges):
                col_i = [row[i] for row in v_hist]
                col_j = [row[j] for row in v_hist]
                pair_key = f"{display_names[i]}_vs_{display_names[j]}"
                pairwise_kappa[pair_key] = compute_cohens_kappa(col_i, col_j)

        return {
            "num_items": len(s_hist),
            "num_judges": num_judges,
            "krippendorff_alpha_nominal": compute_krippendorffs_alpha(v_hist, level="nominal"),
            "krippendorff_alpha_interval": compute_krippendorffs_alpha(s_hist, level="interval"),
            "pairwise_cohens_kappa": pairwise_kappa,
        }
