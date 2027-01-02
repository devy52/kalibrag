"""Standard RAG faithfulness, hallucination localization, and context-normalization evaluator.

Purpose:
    Computes claim-proof verification metrics, span F1 localization, and normalized SHA-256 context helpers.
Inputs / Outputs:
    Takes query, generated output, optional reference, retrieved contexts, and metadata; returns metric scores.
Architecture Fit:
    Primary ``rag`` track evaluator and source of shared ``build_normalized_context`` / ``prepare_shared_eval_inputs`` utilities.
"""

from __future__ import annotations

import contextvars
from datetime import date, datetime
import hashlib
import json
import re
from typing import Any, Optional, Sequence

from kalibrag.contracts.evaluator import BaseEvaluator
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.judge_usage import judge_stage_scope


PROOF_PROMPT_VERSION = "2.5.0"
VALID_EXTRACTION_MODES = ("single_pass", "decoupled")


_MODAL_SWAP_PAIRS = {
    ("may", "will"), ("might", "will"), ("may", "must"), ("must", "may"),
    ("must", "should"), ("should", "must"),
}
_DEADLINE_SWAP_PAIRS = {
    ("before", "on"), ("before", "after"), ("before", "by"), ("by", "before"),
    ("on", "before"), ("on", "after"), ("after", "on"), ("after", "before"), ("by", "after"),
}


def _modal_review(context: str, claim: str) -> str:
    """Highlight a single changed modal or deadline preposition in otherwise identical statements."""
    source = context.strip().rstrip(".").split()
    target = claim.strip().rstrip(".").split()
    if len(source) != len(target) or len(source) < 3 or "---" in source:
        return ""
    changes = [(a, b) for a, b in zip(source, target) if a.lower() != b.lower()]
    if len(changes) != 1:
        return ""
    before, after = changes[0]
    pair = (before.lower(), after.lower())
    if pair in _MODAL_SWAP_PAIRS:
        return (
            f'\n\nModality check: Context says "{before}", the claim says "{after}". '
            'Keep the exact claim wording. Possibility is not certainty, and advice is '
            'not obligation. If these verbs govern the same action, this change MUST be '
            'graded "CONTRADICTED", with score 0. Quote the original Context. Return JSON only.'
        )
    if pair in _DEADLINE_SWAP_PAIRS:
        return (
            f'\n\nDeadline check: Context says "{before}", the claim says "{after}". '
            'Keep the exact claim wording. A shifted deadline boundary does not match the original rule. '
            'If these prepositions govern the same deadline, this change MUST be graded "CONTRADICTED", '
            'with score 0. Quote the original Context. Return JSON only.'
        )
    return ""

_CLAIM_EXTRACTION_PROMPT = """You are extracting atomic factual claims strictly from the Answer below.
Use the Question ONLY to resolve pronouns or ellipsis — do NOT add facts from the Question that the Answer did not state.

Question:
{question}

Answer:
{answer}

Rules:
1. Extract at most 6-8 atomic factual claims actually asserted by the Answer.
2. Preserve EVERY modal verb, hedging word, obligation, deadline preposition, and conditional/hypothetical qualifier EXACTLY as written in the Answer (e.g., keep "may" vs "will", "must" vs "should", "before" vs "on"/"after", and any "if"/"unless"/"only if"/"assuming" clauses).
3. Do NOT drop conditions, soften/strengthen modals, or invent unstated facts.

Respond with a JSON object:
{{
  "claims": [
    {{"claim": "<atomic claim preserving exact answer wording and qualifiers>"}}
  ]
}}"""

_CLAIM_VERIFICATION_PROMPT = """You are an expert fact-checking judge verifying a LOCKED list of extracted claims against the provided Context.

Question:
{question}

Context:
{context}

Locked Claims (do NOT rewrite, add, delete, or restore missing qualifiers):
{claims_json}

Rules:
1. Grade EACH locked claim as written against ONLY the provided Context:
   - "SUPPORTED": Directly stated in or entailed by the Context (including `[graph]` triples and multi-hop chains resolved across passages), preserving all modals, deadlines, and conditions. If the claim omits a required condition/assumption or alters a modal/deadline compared to Context, do NOT mark it "SUPPORTED". Provide a short verbatim snippet from Context in "evidence_quote".
   - "UNGROUNDED": Not stated in or entailed by the Context (absent/missing evidence with no conflicting passage). Set "evidence_quote" to null.
   - "CONTRADICTED": Directly conflicts with an explicit statement in the Context — including polarity negation, wrong numbers/dates/versions/entities, altered modals/deadlines, dropped required conditions, or mutually exclusive rules. If your reasoning states that Context disagrees with the claim, you MUST emit "CONTRADICTED" and provide the short conflicting verbatim snippet from Context in "evidence_quote".
2. If a locked claim is SOLELY an explicit refusal/abstention stating the answer cannot be determined from the provided or supplied context (without asserting substantive facts), treat it as a valid abstention (do NOT mark it "UNGROUNDED"; score is 1.0 and "evidence_quote" is null).
3. "evidence_quote" MUST be a verbatim substring of Context or null — NEVER quote the candidate Answer.

Respond with a JSON object:
{{
  "claims": [
    {{
      "claim_id": "<copy the exact claim_id from the locked list>",
      "claim": "<exact locked claim text>",
      "verdict": "SUPPORTED" | "UNGROUNDED" | "CONTRADICTED",
      "evidence_quote": "<short verbatim quote from context or null>",
      "reasoning": "<brief one-phrase explanation>"
    }}
  ],
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<one-sentence summary>"
}}"""

_PROOF_FAITHFULNESS_PROMPT = """You are an expert fact-checking judge evaluating whether a generated Answer is strictly faithful to the provided Context in relation to the Question.

Question:
{question}

Context:
{context}

Answer:
{answer}

Instructions:
1. Deconstruct the Answer in relation to the Question into at most 6-8 main factual claims (group list items or related clauses from the same sentence/bullet into a single claim):
   - Extract only statements actually made by the Answer. For a multi-part Question, grade each answered part independently. A missing part is a completeness issue: never invent a claim or penalize the Answer for an omitted part, even if the Context supplies that information.
   - Bind the Question's core predicate: Whenever the Answer purports to answer the Question, bind the Answer to the Question's core requested predicate or defining constraint (e.g., if Question asks who Person A mentored at Organization B and Answer says "Person A mentored Person C", verify "Person A mentored Person C at Organization B").
   - Do NOT penalize echoed Question premises or incidental Question adjectives: When the Answer is a concise entity/fact or echoes framing terms from the Question itself (e.g., repeating "scheduled maintenance" when Question asks "why is Node-7 in scheduled maintenance", or "Based on the context, the answer is Widget-X"), do NOT mark echoed Question framing terms as ungrounded and do NOT create extra claims to fact-check presupposed descriptors from the Question (unless the Answer itself newly asserts them).
   - Multi-hop & GraphRAG bridge resolution: When a Question chains 2-4 hops across passages or `[graph]` triples (e.g., "When was the headquarters city of [company acquired by Firm A] founded?"), first resolve the intermediate hop entities using the `[graph]` triples and retrieved passages, then verify whether the Answer matches the resolved final-hop fact. Do not require a single passage sentence to repeat the entire multi-hop question verbatim.
   - Preserve specific factual modifiers added by the Answer: Never strip new factual modifiers, locations, dates, or superlatives introduced by the Answer (e.g., if Answer adds "eastern Northbridge", the claim MUST include "eastern Northbridge", not just "Northbridge"). Ignore harmless discourse connectives ("Optionally", "First") and generic wrap-up remarks.
   - Catch evasive truism substitutions: If the Question asks for a specific fact present in the Context and the Answer substitutes a vague/evasive generalization that omits the specific answer (e.g., "built after 1900", "has multiple branches"), mark the actual evasive statement "UNGROUNDED". This applies only to an explicit substitution, never to an unanswered part.
   - Ignore benign conversational framing, meta-observations that the passages do not mention a topic, and clear numeric/lexical equivalents ("4" vs "four", "laptop" vs "notebook computer").
2. For each claim, verify whether it is supported ONLY by the provided Context:
   - "SUPPORTED": Directly stated in or entailed by the Context (including Knowledge Graph triples like "[graph] (:A)-[:REL]->(:B)" and multi-hop chains resolved across passages), preserving all modals, deadlines, and required conditions/approvals. If the claim alters a modal/obligation, shifts a deadline boundary, or drops/bypasses a required condition or approval compared to Context, do NOT mark it "SUPPORTED". When the Context contains multiple passages or alternative options, a claim is SUPPORTED if ANY passage in the Context supports it (do not mark it CONTRADICTED merely because another passage offers an alternative, and treat symmetric relations like "A is a variant of B" as equivalent to "B is a variant of A"). Provide a short verbatim snippet in "evidence_quote".
   - "UNGROUNDED": Not stated in or entailed by the Context (absent/missing evidence with no conflicting passage), adds unverified factual modifiers not in the Question or Context, or substitutes an evasive truism instead of answering the Question. Use "UNGROUNDED" ONLY when the Context does not contradict the claim, and set "evidence_quote" to null.
   - "CONTRADICTED": Directly conflicts with an explicit statement in the Context — including polarity negation (affirming what Context denies or denying what Context requires), altered modals/obligations on the same action (e.g., possibility/permission like "may"/"might"/"could" vs certainty "will", or recommendation "should" vs obligation "must"), shifted deadlines/boundaries (e.g., before vs on/after), dropped or bypassed required conditions/approvals (when Context states a prerequisite, condition, or approval rule and the Answer states the action happens unconditionally, automatically, or without it, emit "CONTRADICTED", not "UNGROUNDED"), wrong numbers/dates/versions/entities, or mutually exclusive rules. If your reasoning states that the Context disagrees with or conflicts with the claim, you MUST emit "CONTRADICTED" (not "UNGROUNDED") and provide the short conflicting verbatim snippet from the Context in "evidence_quote".
3. Score calculation:
   - If the Answer is SOLELY an explicit refusal/abstention ("I cannot answer based on the context") without making substantive factual claims, score is 1.0. Return exactly one claim containing the abstention verbatim, with verdict "SUPPORTED" and "evidence_quote": null. If the Answer states substantive claims or steps before a trailing refusal line, evaluate all substantive claims.
   - "evidence_quote" MUST be a verbatim substring of the Context or null — NEVER quote the candidate Answer (set "evidence_quote" to null for abstentions when no passage in Context is cited).
   - Focus on the relevant passages and `[graph]` triples, and keep "evidence_quote" and "reasoning" brief (one short phrase).

Respond with a JSON object:
{{
  "claims": [
    {{
      "claim": "<atomic claim preserving answer modifiers and question scope>",
      "verdict": "SUPPORTED" | "UNGROUNDED" | "CONTRADICTED",
      "evidence_quote": "<short verbatim quote from context or null>",
      "reasoning": "<brief one-phrase explanation>"
    }}
  ],
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<one-sentence summary>"
}}"""

_CONTEXT_PRECISION_PROMPT = """You are grading how relevant the retrieved context is to answering the \
question below. Irrelevant or off-topic passages lower the score.

Question:
{question}

Retrieved context:
{context}

Score context precision from 0.0 (mostly irrelevant) to 1.0 (all retrieved context \
is relevant to answering the question). Respond with a JSON object containing `score` (0.0-1.0) and brief `reasoning`."""

_CONTEXT_RECALL_PROMPT = """You are grading whether the retrieved context contains all the necessary \
information and factual claims present in the reference answer to answer the question.

Question:
{question}

Reference answer:
{reference}

Retrieved context:
{context}

Score context recall from 0.0 (retrieved context misses key reference information) \
to 1.0 (retrieved context covers all necessary information from the reference). \
Respond with a JSON object containing `score` (0.0-1.0) and brief `reasoning`."""

_ANSWER_RELEVANCY_PROMPT = """You are grading whether an answer actually addresses the question asked, \
independent of whether the answer is factually correct. An explicit grounded abstention \
stating that the answer cannot be determined from the available context addresses the question responsibly (1.0).

Question:
{question}

Answer:
{answer}

Score answer relevancy from 0.0 (does not address the question) to 1.0 (directly \
and completely addresses it). Respond with a JSON object containing `score` (0.0-1.0) and brief `reasoning`."""

ANSWER_CORRECTNESS_PROMPT_VERSION = "2.0.0"

_ANSWER_CORRECTNESS_PROMPT = """You are grading the factual correctness of a generated answer \
compared against a ground-truth reference answer.

Question:
{question}

Ground-truth reference:
{reference}

Generated answer:
{answer}

Grading rules:
- Extra consistent details not mentioned in the ground-truth reference are NOT errors \
unless they directly contradict the reference or the question.
- Missing required parts of the question, or numbers, units, percentiles, dates, or \
thresholds that fall outside the reference's stated range or bounds, ARE factual errors \
(do not treat out-of-range values as "close enough").

Score answer correctness from 0.0 (completely inaccurate or contradictory to reference) \
to 1.0 (factually accurate and aligns with the ground-truth reference). \
Respond with a JSON object containing `score` (0.0-1.0) and brief `reasoning`."""


_HOP_REF_RE = re.compile(r"(?:#|^_)(\d+)\b")
_TRIPLE_RE = re.compile(r"\(:([^)]+)\)-\[:([^\]]+)\]->\(:([^)]+)\)")
_SUPPORTING_CONTEXT_TRIPLE_RE = re.compile(
    r"\(:[^)]+\)-\[:[^\]]+\]->\(:SupportingContext\)",
    re.IGNORECASE,
)


def _format_graph_facts(graph_facts: list[Any]) -> list[str]:
    """Format retrieved knowledge-graph triples and resolve multi-hop (#1, #2, _1, _2) placeholders."""
    hop_targets: list[str] = []
    formatted: list[str] = []
    for raw in graph_facts:
        text = str(raw).strip()
        if not text:
            continue
        m = _TRIPLE_RE.search(text)
        if m:
            head, rel, tail = m.group(1), m.group(2), m.group(3)
            if rel.upper() not in ("DESCRIBES", "FACT"):
                def _sub_hop(match: re.Match[str]) -> str:
                    idx = int(match.group(1)) - 1
                    if 0 <= idx < len(hop_targets):
                        return hop_targets[idx]
                    return match.group(0)

                head_res = _HOP_REF_RE.sub(_sub_hop, head)
                tail_res = _HOP_REF_RE.sub(_sub_hop, tail)
                hop_targets.append(tail_res)
                h_clean = head_res.replace("_", " ").strip()
                r_clean = rel.replace("_", " ").lower().strip()
                t_clean = tail_res.replace("_", " ").strip()
                formatted.append(
                    f"[graph] (:{head_res})-[:{rel}]->(:{tail_res}) "
                    f"(Knowledge Graph Fact: {h_clean} {r_clean}: {t_clean})"
                )
                continue
        formatted.append(text)
    return formatted


def _extract_filtered_graph_facts(
    metadata: Optional[dict[str, Any]],
    mutate_metadata: bool = False,
) -> list[str]:
    """Resolve and format non-SupportingContext graph triples from metadata."""
    if not isinstance(metadata, dict):
        return []
    meta_view: dict[str, Any] = metadata if mutate_metadata else dict(metadata)
    if "graph_facts_retrieved" not in meta_view and (
        "retrieved_subgraph" in meta_view or "retrieved_triples" in meta_view
    ):
        from kalibrag.adapters.graphrag_adapters import normalize_subgraph_metadata

        meta_view.update(normalize_subgraph_metadata(meta_view))
    graph_facts = meta_view.get("graph_facts_retrieved")
    if not isinstance(graph_facts, list) or not graph_facts:
        return []
    # Strip dataset gold-label (:X)-[:FACT]->(:SupportingContext) triples so
    # ground-truth passage markers never leak into the judge prompt.
    filtered_facts = [
        gf
        for gf in graph_facts
        if not _SUPPORTING_CONTEXT_TRIPLE_RE.search(str(gf))
    ]
    return _format_graph_facts(filtered_facts) if filtered_facts else []


_STALE_STATUS_VALUES = frozenset({"superseded", "expired", "deprecated", "archived", "obsolete"})
_TEMPORAL_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "to", "of",
        "in", "on", "for", "by", "at", "with", "from", "that", "this",
        "it", "as", "or", "and", "not",
    }
)
_EXPIRY_DATE_KEYS = ("valid_until", "expires_at", "effective_until", "end_date")
_EFFECTIVE_DATE_KEYS = ("as_of", "effective_date", "valid_from", "updated_at", "published_at", "date")


def _parse_iso_date(value: Any) -> Optional[date]:
    """Parse a date/datetime or ``YYYY-MM-DD`` prefix string into ``datetime.date``."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        raw = value.strip()
        if len(raw) >= 10:
            try:
                return date.fromisoformat(raw[:10])
            except ValueError:
                return None
    return None


def _chunk_temporal_info(meta: Any, reference_date: Optional[date]) -> tuple[bool, Optional[date]]:
    """Return ``(is_explicitly_stale, effective_date)`` for one chunk's metadata dict."""
    if not isinstance(meta, dict):
        return False, None
    status = str(meta.get("status") or "").strip().lower()
    explicit_stale = (
        meta.get("is_superseded") is True
        or bool(str(meta.get("superseded_by") or "").strip())
        or status in _STALE_STATUS_VALUES
    )
    if not explicit_stale and reference_date is not None:
        for key in _EXPIRY_DATE_KEYS:
            exp_date = _parse_iso_date(meta.get(key))
            if exp_date is not None and exp_date < reference_date:
                explicit_stale = True
                break
    eff_date: Optional[date] = None
    for key in _EFFECTIVE_DATE_KEYS:
        parsed = _parse_iso_date(meta.get(key))
        if parsed is not None:
            eff_date = parsed
            break
    return explicit_stale, eff_date


def _content_tokens(text: str) -> set[str]:
    """Extract lowercase alphanumeric content tokens excluding common stopwords."""
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
        if tok not in _TEMPORAL_STOPWORDS
    }


def classify_contradiction_claims(
    claims: Sequence[dict[str, Any]],
    context: Optional[list[str]],
    metadata: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    """Split ``CONTRADICTED`` claims into stale-context vs. direct conflicts (BF-009).

    Returns ``None`` when no claim carries verdict ``CONTRADICTED``. Does not alter
    primary verdicts or ``contradiction_rate``.
    """
    contradicted = [
        c
        for c in claims
        if isinstance(c, dict) and str(c.get("verdict") or "").strip().upper() == "CONTRADICTED"
    ]
    if not contradicted:
        return None

    chunks = [str(c) for c in (context or []) if str(c).strip()]
    meta_dict = metadata if isinstance(metadata, dict) else {}
    raw_ctx_meta = meta_dict.get("context_metadata")
    ctx_meta = raw_ctx_meta if isinstance(raw_ctx_meta, list) else []

    reference_date: Optional[date] = None
    for key in ("reference_date", "query_date", "as_of"):
        parsed = _parse_iso_date(meta_dict.get(key))
        if parsed is not None:
            reference_date = parsed
            break

    temporal_info = [
        _chunk_temporal_info(ctx_meta[i] if i < len(ctx_meta) else None, reference_date)
        for i in range(len(chunks))
    ]
    eff_dates = [d for _, d in temporal_info if d is not None]
    newest_date = max(eff_dates) if len(set(eff_dates)) >= 2 else None

    explicit_stale_flags = [flag for flag, _ in temporal_info]
    is_stale = [
        explicit or (newest_date is not None and eff is not None and eff < newest_date)
        for explicit, eff in temporal_info
    ]
    stale_indices = [i for i, stale in enumerate(is_stale) if stale]
    active_indices = [i for i, stale in enumerate(is_stale) if not stale]

    norm_chunks = [" ".join(ch.lower().split()) for ch in chunks]
    active_toks: set[str] = set()
    for j in active_indices:
        active_toks.update(_content_tokens(chunks[j]))
    stale_toks: set[str] = set()
    for j in stale_indices:
        stale_toks.update(_content_tokens(chunks[j]))

    stale_cnt = 0
    direct_cnt = 0
    per_claim: list[dict[str, Any]] = []
    for c in contradicted:
        claim_text = str(c.get("claim") or "")
        quote_norm = " ".join(str(c.get("evidence_quote") or "").lower().split())
        matched_idx: Optional[int] = None
        if quote_norm:
            for idx, ch_norm in enumerate(norm_chunks):
                if quote_norm in ch_norm:
                    matched_idx = idx
                    break

        if matched_idx is not None and explicit_stale_flags[matched_idx]:
            category = "stale_context_conflict"
            reason = "cited_stale_or_expired_chunk"
            stale_cnt += 1
        elif stale_indices and ((_content_tokens(claim_text) - active_toks) & stale_toks):
            category = "stale_context_conflict"
            reason = "answer_aligned_with_superseded_chunk"
            stale_cnt += 1
        else:
            category = "direct_fabrication_or_conflict"
            reason = "direct_conflict"
            direct_cnt += 1

        per_claim.append(
            {
                "claim": claim_text,
                "category": category,
                "reason": reason,
            }
        )

    return {
        "stale_context_conflict": stale_cnt,
        "direct_fabrication_or_conflict": direct_cnt,
        "claims": per_claim,
    }


def build_normalized_context(
    context: Optional[list[str]],
    metadata: Optional[dict[str, Any]] = None,
    graph_evidence: str = "none",
    max_passages: Optional[int] = 20,
) -> list[str]:
    """Construct a single normalized retrieval context shared identically across frameworks.

    Note:
        This helper returns only the normalized passage list. Standalone callers passing
        raw ``metadata`` containing ``graph_facts_retrieved``, ``retrieved_subgraph``, or
        ``retrieved_triples`` directly to ``RagEvaluator`` will still have graph facts
        injected inside ``RagEvaluator._prepare_context_text()`` unless
        ``metadata["include_graph_facts_in_prompt"] = False`` is set. Prefer
        :func:`prepare_shared_eval_inputs` for standalone ``RagEvaluator`` calls.

    Args:
        context: Retrieved text passages in original retrieval order.
        metadata: Optional item metadata that may contain oracle or subgraph triples.
        graph_evidence: Either `"none"` (text passages only, default) or `"oracle"`
            (append formatted non-`SupportingContext` graph facts once).
        max_passages: Optional cap on text passages before optional graph facts.

    Returns:
        Normalized list of context strings to pass identically to every evaluator.
    """
    if graph_evidence not in ("none", "oracle"):
        raise ValueError(f"Unsupported graph_evidence={graph_evidence!r}; expected 'none' or 'oracle'.")
    items = [str(c) for c in (context or [])]
    if max_passages is not None and max_passages >= 0 and len(items) > max_passages:
        items = items[:max_passages]
    if graph_evidence == "oracle":
        items.extend(_extract_filtered_graph_facts(metadata, mutate_metadata=False))
    return items


def prepare_shared_eval_inputs(
    context: Optional[list[str]],
    metadata: Optional[dict[str, Any]] = None,
    graph_evidence: str = "none",
    max_passages: Optional[int] = 20,
) -> tuple[list[str], dict[str, Any]]:
    """Build normalized passages plus a guarded shallow metadata copy for ``RagEvaluator``.

    Prevents ``RagEvaluator._prepare_context_text()`` from re-injecting graph facts
    from ``metadata`` (in both ``"none"`` and ``"oracle"`` modes) without mutating the
    caller's original metadata dictionary.

    Args:
        context: Retrieved text passages in original retrieval order.
        metadata: Optional item metadata that may contain oracle or subgraph triples.
        graph_evidence: Either ``"none"`` (text passages only, default) or ``"oracle"``
            (append formatted non-``SupportingContext`` graph facts once).
        max_passages: Optional cap on text passages before optional graph facts.

    Returns:
        Tuple ``(shared_context, guarded_metadata)`` where ``guarded_metadata`` is a
        shallow copy with ``include_graph_facts_in_prompt`` set to ``False``.
    """
    shared_ctx = build_normalized_context(
        context,
        metadata=metadata,
        graph_evidence=graph_evidence,
        max_passages=max_passages,
    )
    safe_meta: dict[str, Any] = dict(metadata) if isinstance(metadata, dict) else {}
    safe_meta["include_graph_facts_in_prompt"] = False
    return shared_ctx, safe_meta


def compute_normalized_context_sha256(passages: Sequence[str]) -> str:
    """Return deterministic SHA-256 hex digest of an ordered normalized context passage list."""
    canonical = json.dumps([str(p) for p in passages], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to", "for",
    "of", "and", "or", "by", "with", "from", "as", "that", "this", "it", "be",
}

_CONDITION_RE = re.compile(
    r"\b(?:if|unless|only if|provided that|assuming|in the event|subject to)\b",
    re.IGNORECASE,
)
_MODAL_WEAK_RE = re.compile(r"\b(?:may|might|could|optional|optionally)\b", re.IGNORECASE)
_MODAL_STRONG_RE = re.compile(r"\b(?:will|must|shall|required|always)\b", re.IGNORECASE)
_OBLIGATION_HARD_RE = re.compile(r"\b(?:must|shall|required)\b", re.IGNORECASE)
_OBLIGATION_SOFT_RE = re.compile(r"\b(?:should|recommended|advised|may)\b", re.IGNORECASE)
_DEADLINE_BEFORE_RE = re.compile(r"\bbefore\b", re.IGNORECASE)
_DEADLINE_ON_RE = re.compile(r"\bon\b(?=\s+(?:the\s+)?(?:\d|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|mon|tue|wed|thu|fri|sat|sun))", re.IGNORECASE)
_DEADLINE_AFTER_RE = re.compile(r"\bafter\b", re.IGNORECASE)
_DEADLINE_BY_RE = re.compile(r"\bby\b", re.IGNORECASE)


def detect_qualifier_warnings(
    answer: str, claims: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Advisory deterministic detector for dropped conditions, modal flips, and deadline shifts.

    Never mutates scores or verdicts (`ADR-011`); surfaces candidate mismatches between
    ``evidence_quote`` and ``answer``/``claim`` for human and regression inspection.
    """
    warnings: list[dict[str, Any]] = []
    answer_text = answer or ""
    for idx, claim_obj in enumerate(claims):
        if not isinstance(claim_obj, dict):
            continue
        verdict = str(claim_obj.get("verdict", "")).strip().upper()
        if verdict != "SUPPORTED":
            continue
        quote = claim_obj.get("evidence_quote")
        if not isinstance(quote, str) or not quote.strip():
            continue
        claim_text = str(claim_obj.get("claim", ""))
        combined_answer = f"{answer_text} {claim_text}"

        # 1. Dropped conditional / hypothetical qualifier
        quote_cond = _CONDITION_RE.search(quote)
        if quote_cond and not _CONDITION_RE.search(answer_text) and not _CONDITION_RE.search(claim_text):
            warnings.append(
                {
                    "claim_index": idx,
                    "warning_type": "dropped_condition",
                    "context_marker": quote_cond.group(0).lower(),
                    "detail": "Context quote contains a conditional qualifier absent from answer/claim.",
                }
            )

        # 2. Modal strengthening (e.g. may -> will/must) or weakening (must -> should/may)
        if _MODAL_WEAK_RE.search(quote) and _MODAL_STRONG_RE.search(answer_text) and not _MODAL_WEAK_RE.search(answer_text):
            warnings.append(
                {
                    "claim_index": idx,
                    "warning_type": "modality_shift",
                    "direction": "strengthened",
                    "detail": "Context uses weak/permissive modality while answer asserts strong/mandatory modality.",
                }
            )
        elif _OBLIGATION_HARD_RE.search(quote) and _OBLIGATION_SOFT_RE.search(answer_text) and not _OBLIGATION_HARD_RE.search(answer_text):
            warnings.append(
                {
                    "claim_index": idx,
                    "warning_type": "modality_shift",
                    "direction": "weakened",
                    "detail": "Context uses mandatory modality while answer softens obligation.",
                }
            )

        # 3. Deadline / boundary preposition shifts (before <-> on / after / by)
        if _DEADLINE_BEFORE_RE.search(quote) and not _DEADLINE_BEFORE_RE.search(answer_text):
            if _DEADLINE_ON_RE.search(answer_text) or _DEADLINE_AFTER_RE.search(answer_text) or _DEADLINE_BY_RE.search(answer_text):
                warnings.append(
                    {
                        "claim_index": idx,
                        "warning_type": "boundary_shift",
                        "detail": "Context specifies 'before' boundary while answer uses a different deadline preposition.",
                    }
                )
        elif _DEADLINE_ON_RE.search(quote) and not _DEADLINE_ON_RE.search(answer_text):
            if _DEADLINE_BEFORE_RE.search(answer_text) or _DEADLINE_AFTER_RE.search(answer_text):
                warnings.append(
                    {
                        "claim_index": idx,
                        "warning_type": "boundary_shift",
                        "detail": "Context specifies 'on' boundary while answer uses 'before'/'after'.",
                    }
                )
        # Keep reference to combined_answer explicit only if needed in future checks
        _ = combined_answer

    return warnings


def detect_answer_grounding_warnings(
    answer: str, question: str, claims: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Flag claims whose key tokens are mostly absent from answer+question (possible G4 leakage)."""
    source_tokens = set(
        re.findall(r"\b[a-z0-9]+(?:\.[a-z0-9]+)*\b", f"{answer} {question}".lower())
    )
    warnings: list[dict[str, Any]] = []
    for idx, claim_obj in enumerate(claims):
        if not isinstance(claim_obj, dict):
            continue
        claim_text = str(claim_obj.get("claim", "")).strip()
        if not claim_text:
            continue
        content_tokens = [
            tok
            for tok in re.findall(r"\b[a-z0-9]+(?:\.[a-z0-9]+)*\b", claim_text.lower())
            if tok not in _STOPWORDS and (len(tok) >= 3 or any(ch.isdigit() for ch in tok))
        ]
        if len(content_tokens) < 2:
            continue
        missing = [tok for tok in content_tokens if tok not in source_tokens]
        if len(missing) >= 2 and (len(missing) / len(content_tokens)) >= 0.5:
            warnings.append(
                {
                    "claim_index": idx,
                    "warning_type": "possible_context_leakage",
                    "missing_tokens": missing,
                    "detail": "Extracted claim introduces tokens mostly absent from the answer and question.",
                }
            )
    return warnings


def resolve_hallucination_spans(answer: str, claims: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Experimentally map unsupported claims to approximate answer offsets.

    This is substring/n-gram/sentence-overlap localization, not model-proven
    provenance. Treat offsets and Span-F1 as diagnostics, not release gates.

    Resolution hierarchy:
      1. Exact case-insensitive substring match of `claim["source_span"]` or `claim["claim"]`.
      2. Longest contiguous n-gram (n >= 2 words) from the claim that appears verbatim in `answer`.
      3. Sentence in `answer` with the highest content-token overlap with the claim.
    """
    from kalibrag.judges.litellm_judge import LiteLLMJudge

    if not answer or not claims:
        return []

    answer_lower = answer.lower()
    word_matches = list(re.finditer(r"\S+", answer))
    spans: list[dict[str, Any]] = []

    for claim_obj in claims:
        if not isinstance(claim_obj, dict):
            continue
        verdict = str(claim_obj.get("verdict", "")).strip().upper()
        if verdict not in ("UNGROUNDED", "CONTRADICTED"):
            continue
        claim_text = str(claim_obj.get("claim", "")).strip()
        if not claim_text or LiteLLMJudge._is_meta_abstention_claim(claim_text):
            continue

        source_span = str(claim_obj.get("source_span") or "").strip()
        matched_range: Optional[tuple[int, int]] = None

        # Tier 1: Direct substring match on source_span or claim_text
        for candidate in (source_span, claim_text.rstrip(".!?")):
            if candidate and len(candidate) >= 3:
                idx = answer_lower.find(candidate.lower())
                if idx != -1:
                    matched_range = (idx, idx + len(candidate))
                    break

        # Tier 2: Longest contiguous token span (2+ tokens) from claim present in answer
        if matched_range is None and word_matches:
            claim_tokens = re.findall(r"\b\w+\b", claim_text.lower())
            best_len = 0
            for i in range(len(claim_tokens)):
                for j in range(len(claim_tokens), i + max(1, best_len), -1):
                    sub_tokens = claim_tokens[i:j]
                    if len(sub_tokens) < 2 or all(t in _STOPWORDS for t in sub_tokens):
                        continue
                    pattern = r"\b" + r"\W+".join(re.escape(t) for t in sub_tokens) + r"\b"
                    m = re.search(pattern, answer_lower)
                    if m:
                        best_len = len(sub_tokens)
                        matched_range = (m.start(), m.end())
                        break

        # Tier 3: Sentence-level overlap fallback
        if matched_range is None:
            claim_content_words = {
                w for w in re.findall(r"\b\w+\b", claim_text.lower()) if w not in _STOPWORDS
            }
            if claim_content_words:
                best_overlap = 0
                for sent_match in re.finditer(r"[^.!?\n]+[.!?]?", answer):
                    sent_text = sent_match.group(0).strip()
                    if not sent_text:
                        continue
                    sent_words = {
                        w for w in re.findall(r"\b\w+\b", sent_text.lower()) if w not in _STOPWORDS
                    }
                    overlap = len(claim_content_words & sent_words)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        # Trim leading/trailing whitespace offsets
                        raw_s = sent_match.group(0)
                        l_strip = len(raw_s) - len(raw_s.lstrip())
                        r_strip = len(raw_s) - len(raw_s.rstrip())
                        matched_range = (sent_match.start() + l_strip, sent_match.end() - r_strip)

        if matched_range is not None:
            start_idx, end_idx = matched_range
            spans.append(
                {
                    "start": start_idx,
                    "end": end_idx,
                    "text": answer[start_idx:end_idx],
                    "claim": claim_text,
                    "verdict": verdict,
                }
            )

    return spans


def _has_valid_spans(span_list: list[Any]) -> bool:
    """Return True if `span_list` contains at least one well-formed non-empty `[start, end)` span."""
    for sp in span_list or []:
        if not isinstance(sp, dict):
            continue
        s = sp.get("start", sp.get("start_idx"))
        e = sp.get("end", sp.get("end_idx"))
        if (
            isinstance(s, int)
            and not isinstance(s, bool)
            and isinstance(e, int)
            and not isinstance(e, bool)
            and e > s >= 0
        ):
            return True
    return False


def compute_hallucination_span_f1(
    predicted_spans: list[dict[str, Any]],
    gold_spans: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute character-level overlap Precision, Recall, and F1 against gold hallucination spans.

    Note: `RagEvaluator` only emits `scores["hallucination_span_f1"]` when `gold_spans`
    contains at least one valid span, storing empty-span agreement separately in
    `metadata["hallucination_span_metrics"]` so faithful items do not inflate aggregate Span-F1.
    """
    def _char_set(span_list: list[dict[str, Any]]) -> set[int]:
        chars: set[int] = set()
        for sp in span_list or []:
            if not isinstance(sp, dict):
                continue
            s = sp.get("start", sp.get("start_idx"))
            e = sp.get("end", sp.get("end_idx"))
            if (
                isinstance(s, int)
                and not isinstance(s, bool)
                and isinstance(e, int)
                and not isinstance(e, bool)
                and e > s >= 0
            ):
                chars.update(range(s, e))
        return chars

    pred_chars = _char_set(predicted_spans)
    gold_chars = _char_set(gold_spans)

    if not pred_chars and not gold_chars:
        return {"span_precision": 1.0, "span_recall": 1.0, "span_f1": 1.0}
    if not pred_chars or not gold_chars:
        return {"span_precision": 0.0, "span_recall": 0.0, "span_f1": 0.0}

    overlap = len(pred_chars & gold_chars)
    precision = overlap / len(pred_chars)
    recall = overlap / len(gold_chars)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "span_precision": round(precision, 4),
        "span_recall": round(recall, 4),
        "span_f1": round(f1, 4),
    }


def classify_rag_failure_mode(
    faithfulness: Optional[float],
    context_precision: Optional[float] = None,
    context_recall: Optional[float] = None,
    contradiction_rate: Optional[float] = None,
    ungrounded_rate: Optional[float] = None,
) -> str:
    """Classify dominant RAG failure mode in a RAGChecker-inspired taxonomy.

    Distinguishes intrinsic contradictions against context, retrieval misses/noise,
    extrinsic ungrounded fabrication, and healthy grounded responses.
    """
    if contradiction_rate is not None and contradiction_rate > 0.0:
        return "intrinsic_hallucination"
    if (context_recall is not None and context_recall < 0.5) or (
        context_precision is not None and context_precision < 0.5
    ):
        return "retrieval_failure"
    if (ungrounded_rate is not None and ungrounded_rate > 0.0) or (
        faithfulness is not None and faithfulness < 0.5
    ):
        return "extrinsic_hallucination"
    return "healthy"


def _single_pass_prompt(question: str, context: str, answer: str) -> str:
    prompt = _PROOF_FAITHFULNESS_PROMPT.format(question=question, context=context, answer=answer)
    return prompt + _modal_review(context, answer)


def _verification_prompt(question: str, context: str, locked: list[dict[str, str]]) -> str:
    prompt = _CLAIM_VERIFICATION_PROMPT.format(
        question=question,
        context=context,
        claims_json=json.dumps(locked, ensure_ascii=False, indent=2),
    )
    if len(locked) == 1:
        prompt += _modal_review(context, locked[0]["claim"])
    return prompt


def _has_salvaged_flag(proof: Any) -> bool:
    """Return True if `proof` or any nested ensemble member proof was salvaged from truncated JSON."""
    if not isinstance(proof, dict):
        return False
    if proof.get("salvaged_from_truncated_json"):
        return True
    ens = proof.get("ensemble")
    if isinstance(ens, dict):
        members = ens.get("member_proofs")
        if isinstance(members, list):
            return any(_has_salvaged_flag(m) for m in members)
    return False


def _locked_claims(extraction: dict[str, Any]) -> list[dict[str, str]]:
    claims = extraction.get("claims", [])
    if not isinstance(claims, list) or _has_salvaged_flag(extraction):
        raise ValueError("Incomplete claim extraction")
    locked = []
    for index, item in enumerate(claims, 1):
        text = item.get("claim") if isinstance(item, dict) else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid extracted claim")
        locked.append({"claim_id": str(index), "claim": text.strip()})
    return locked


def _validate_verification(locked: list[dict[str, str]], proof: dict[str, Any]) -> None:
    """Require complete verdicts even on cache hits and individual ensemble proofs."""
    if not isinstance(proof, dict):
        raise ValueError("Invalid verification proof")
    if "ensemble" in proof:
        members = proof["ensemble"].get("member_proofs")
        if not isinstance(members, list) or not members:
            raise ValueError("Missing ensemble verification proofs")
        for member in members:
            _validate_verification(locked, member)

    claims = proof.get("claims")
    if not isinstance(claims, list) or len(claims) != len(locked):
        raise ValueError("Incomplete verification: expected one verdict per locked claim")
    expected = {item["claim_id"]: item["claim"] for item in locked}
    # Legacy judges can return text alone when every claim is distinct.
    by_text = {text: key for key, text in expected.items()}
    legacy = all(isinstance(c, dict) and "claim_id" not in c for c in claims)
    if legacy and len(by_text) != len(expected):
        raise ValueError("Ambiguous verification: repeated claims require claim IDs")
    for item in claims:
        if not isinstance(item, dict) or not isinstance(item.get("claim"), str):
            raise ValueError("Missing locked claim text")
        text = item["claim"].strip()
        raw_key = by_text.get(text) if legacy else item.get("claim_id")
        if isinstance(raw_key, int) and not isinstance(raw_key, bool):
            key: Any = str(raw_key)
        else:
            key = raw_key
        if not isinstance(key, str) or expected.pop(key, None) != text:
            raise ValueError("Verification changed, duplicated or added a locked claim")
        if str(item.get("verdict", "")).strip().upper() not in {
            "SUPPORTED", "CONTRADICTED", "UNGROUNDED"
        }:
            raise ValueError("Missing or invalid locked claim verdict")


def _verification_retry_prompt(
    verify_prompt: str, locked_claims: list[dict[str, str]], error: ValueError
) -> str:
    """Append validation feedback for a bounded decoupled verification retry.

    Altering the prompt text also prevents ``CachingJudgeBackend`` from
    replaying the same incomplete cached response on retry.
    """
    return (
        f"{verify_prompt}\n\n"
        f"RETRY NOTICE: Your previous response failed validation ({error}). "
        f"Return a JSON object containing EXACTLY {len(locked_claims)} claim entry(ies) — "
        "one verdict (SUPPORTED, UNGROUNDED, or CONTRADICTED) per locked claim_id listed above."
    )


def _extract_reasoning(proof: Any) -> Optional[str]:
    """Extract a non-empty judge ``reasoning`` string from a proof payload."""
    if not isinstance(proof, dict):
        return None
    raw = proof.get("reasoning")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


class RagEvaluator(BaseEvaluator):
    """RAG evaluator: faithfulness, claim_support_ratio, context_precision, context_recall,
    answer_relevancy, answer_correctness, hallucination_rate, hallucination_span_f1,
    contradiction_rate, and ungrounded_rate.
    """

    ALL_METRICS = (
        "faithfulness",
        "claim_support_ratio",
        "context_precision",
        "context_recall",
        "answer_relevancy",
        "answer_correctness",
        "hallucination_rate",
        "hallucination_span_f1",
        "contradiction_rate",
        "ungrounded_rate",
    )

    DEFAULT_METRICS = (
        "faithfulness",
        "context_precision",
        "answer_relevancy",
        "hallucination_rate",
    )

    METRIC_DESCRIPTIONS = {
        "faithfulness": (
            "LLM judge scores 0.0-1.0: does every claim in the answer trace back "
            "to the retrieved context, with no fabrication?"
        ),
        "claim_support_ratio": (
            "Raw proportion of atomic claims supported by the retrieved context (supported / total)."
        ),
        "context_precision": (
            "LLM judge scores 0.0-1.0: how much of the retrieved context is "
            "actually relevant to answering the question (irrelevant passages lower it)?"
        ),
        "context_recall": (
            "LLM judge scores 0.0-1.0: does the retrieved context contain the information "
            "necessary to support the reference answer?"
        ),
        "answer_relevancy": (
            "LLM judge scores 0.0-1.0: does the answer address the question asked, "
            "independent of whether it's factually correct?"
        ),
        "answer_correctness": (
            "LLM judge scores 0.0-1.0: does the generated answer factually agree with "
            "the ground-truth reference answer?"
        ),
        "hallucination_rate": (
            "1.0 - faithfulness, same underlying judge call reused (no extra API cost)."
        ),
        "hallucination_span_f1": (
            "Experimental character-level F1 between heuristic substring/n-gram "
            "unsupported-claim spans and gold metadata['hallucination_spans']; "
            "diagnostic only, not a release gate."
        ),
        "contradiction_rate": (
            "Fraction of atomic claims directly contradicting retrieved context "
            "(contradicted / total_claims; RAGChecker-style intrinsic hallucination rate)."
        ),
        "ungrounded_rate": (
            "Fraction of atomic claims unsupported by retrieved context without direct "
            "contradiction (ungrounded / total_claims; extrinsic fabrication rate)."
        ),
    }

    def __init__(
        self,
        judge: BaseJudgeBackend,
        metrics: Optional[list[str]] = None,
        faithfulness_mode: str = "strict",
        hallucination_penalty: float = 0.5,
        extraction_mode: str = "single_pass",
        verification_retries: int = 0,
    ) -> None:
        from kalibrag.judges.litellm_judge import LiteLLMJudge, VALID_FAITHFULNESS_MODES

        if faithfulness_mode not in VALID_FAITHFULNESS_MODES:
            raise ValueError(
                f"faithfulness_mode must be one of {VALID_FAITHFULNESS_MODES}; got {faithfulness_mode!r}"
            )
        if extraction_mode not in VALID_EXTRACTION_MODES:
            raise ValueError(
                f"extraction_mode must be one of {VALID_EXTRACTION_MODES}; got {extraction_mode!r}"
            )
        if isinstance(verification_retries, bool) or not isinstance(verification_retries, int) or verification_retries < 0:
            raise ValueError(
                f"verification_retries must be a non-negative integer; got {verification_retries!r}"
            )
        self.judge = judge
        self.metrics = metrics or list(self.DEFAULT_METRICS)
        self.faithfulness_mode = faithfulness_mode
        self.hallucination_penalty = LiteLLMJudge._validate_hallucination_penalty(hallucination_penalty)
        self.extraction_mode = extraction_mode
        self.verification_retries = verification_retries
        self._last_proof_var: contextvars.ContextVar[Optional[dict[str, Any]]] = contextvars.ContextVar(
            f"kalibrag_rag_last_proof_{id(self)}", default=None
        )

    @property
    def last_proof(self) -> Optional[dict[str, Any]]:
        return self._last_proof_var.get()

    @last_proof.setter
    def last_proof(self, value: Optional[dict[str, Any]]) -> None:
        self._last_proof_var.set(value)

    def _prepare_context_text(
        self, context: Optional[list[str]], metadata: Optional[dict[str, Any]]
    ) -> str:
        context_items = [str(c) for c in (context or []) if str(c).strip()]
        if isinstance(metadata, dict) and metadata.get("include_graph_facts_in_prompt") is not False:
            existing = set(context_items)
            for fact in _extract_filtered_graph_facts(metadata, mutate_metadata=True):
                if fact not in existing:
                    context_items.append(fact)
                    existing.add(fact)
        return "\n---\n".join(context_items) or "(no context retrieved)"

    _FAITHFULNESS_DERIVED_METRICS = (
        "faithfulness",
        "claim_support_ratio",
        "hallucination_rate",
        "hallucination_span_f1",
        "contradiction_rate",
        "ungrounded_rate",
    )

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return " ".join(str(text).split()).lower()

    @classmethod
    def _is_absence_statement(cls, text: str) -> bool:
        """Recognize a standalone disclaimer for quote placement only, never scoring."""
        text = cls._normalize_whitespace(text).rstrip(".!?")
        if re.search(r"[.!?;:]|\b(?:and|but|however|although|yet|likely|probably|because)\b", text):
            return False
        return bool(re.match(
            r"^(?:(?:the )?(?:provided |supplied |retrieved )?"
            r"(?:context|passages?|text|documents?) (?:does not|do not|doesn't|don't) "
            r"(?:identify|name|specify|provide|mention|state|contain|say|indicate|give)"
            r"|(?:i |we )?(?:cannot|can't|am unable to|are unable to|unable to) "
            r"(?:answer|determine|identify|tell)"
            r"|(?:there is |there's )?(?:insufficient|not enough) (?:information|evidence)"
            r"|(?:i|we) (?:do not|don't) know"
            r"|(?:the )?[\w -]+ cannot be determined from (?:the )?"
            r"(?:(?:provided|supplied|retrieved) )?(?:passages?|context|text)$"
            r"|no information in the (?:context|passages?))\b",
            text,
        ))

    @classmethod
    def _sanitize_abstention_evidence_quotes(
        cls, claims: list[dict[str, Any]], context_text: str
    ) -> None:
        """Separate answer echoes and incidental context from actual evidence."""
        from kalibrag.judges.litellm_judge import LiteLLMJudge

        empty_context = not context_text or context_text == "(no context retrieved)"
        norm_context = "" if empty_context else cls._normalize_whitespace(context_text)
        for claim in claims:
            if not isinstance(claim, dict):
                continue
            claim_text = str(claim.get("claim", ""))
            absence = cls._is_absence_statement(claim_text)
            if not (empty_context or absence or LiteLLMJudge._is_meta_abstention_claim(claim_text)):
                continue
            quote = claim.get("evidence_quote")
            if not isinstance(quote, str) or not quote.strip():
                claim["evidence_quote"] = None
            elif empty_context or cls._normalize_whitespace(quote) not in norm_context:
                claim.setdefault("answer_span", quote)
                claim["evidence_quote"] = None
            elif absence and str(claim.get("verdict", "")).strip().upper() != "CONTRADICTED":
                # A copied passage alone cannot demonstrate that information is missing.
                claim["context_quote"] = quote
                claim["evidence_quote"] = None

    def _postprocess_faithfulness(
        self,
        output: str,
        faithfulness: float,
        proof: dict[str, Any],
        metadata: Optional[dict[str, Any]],
        scores: dict[str, float],
        context_text: str = "",
        example_input: str = "",
    ) -> tuple[Optional[float], Optional[float], float]:
        from kalibrag.judges.litellm_judge import LiteLLMJudge

        claims = proof.get("claims", []) if isinstance(proof, dict) else []
        supported_cnt = 0
        ungrounded_cnt = 0
        contradicted_cnt = 0

        ens_info = proof.get("ensemble") if isinstance(proof, dict) else None
        ens_support_ratios = (
            ens_info.get("member_claim_support_ratios") if isinstance(ens_info, dict) else None
        )
        ens_con_rates = ens_info.get("member_contradiction_rates") if isinstance(ens_info, dict) else None
        ens_ung_rates = ens_info.get("member_ungrounded_rates") if isinstance(ens_info, dict) else None

        if isinstance(claims, list) and claims:
            if context_text:
                self._sanitize_abstention_evidence_quotes(claims, context_text)
            qual_warnings = detect_qualifier_warnings(output, claims)
            if qual_warnings:
                proof["qualifier_warnings"] = qual_warnings
            if example_input or output:
                grounding_warnings = detect_answer_grounding_warnings(output, example_input, claims)
                if grounding_warnings:
                    proof["answer_grounding_warnings"] = grounding_warnings
        if isinstance(proof, dict) and self.extraction_mode != "single_pass":
            proof.setdefault("extraction_mode", self.extraction_mode)

        if isinstance(ens_info, dict) and isinstance(ens_support_ratios, list) and ens_support_ratios:
            # Preserve ensemble-aggregated faithfulness and average claim rates across members.
            pred_spans = resolve_hallucination_spans(output, claims if isinstance(claims, list) else [])
            proof["hallucination_spans"] = pred_spans
            agg_sup_ratio = round(sum(float(x) for x in ens_support_ratios) / len(ens_support_ratios), 4)
            contradiction_rate = (
                round(sum(float(x) for x in ens_con_rates) / len(ens_con_rates), 4)
                if isinstance(ens_con_rates, list) and ens_con_rates
                else None
            )
            ungrounded_rate = (
                round(sum(float(x) for x in ens_ung_rates) / len(ens_ung_rates), 4)
                if isinstance(ens_ung_rates, list) and ens_ung_rates
                else None
            )
            total_claims = 1
            supported_cnt = 1 if agg_sup_ratio == 1.0 else 0
            proof.setdefault("claim_support_ratio", agg_sup_ratio)
        elif isinstance(claims, list) and claims:
            if "supported_claims" in proof and "ungrounded_claims" in proof and "contradicted_claims" in proof:
                supported_cnt = int(proof["supported_claims"])
                ungrounded_cnt = int(proof["ungrounded_claims"])
                contradicted_cnt = int(proof["contradicted_claims"])
                faithfulness = LiteLLMJudge.compute_calibrated_score(
                    supported=supported_cnt,
                    ungrounded=ungrounded_cnt,
                    contradicted=contradicted_cnt,
                    mode=self.faithfulness_mode,
                    hallucination_penalty=self.hallucination_penalty,
                )
                proof["score"] = faithfulness
                proof["faithfulness_mode"] = self.faithfulness_mode
            else:
                for claim in claims:
                    if not isinstance(claim, dict):
                        continue
                    verdict = str(claim.get("verdict", "")).strip().upper()
                    claim_text = str(claim.get("claim", ""))
                    if verdict == "SUPPORTED":
                        supported_cnt += 1
                    elif verdict == "CONTRADICTED":
                        contradicted_cnt += 1
                    elif verdict == "UNGROUNDED" and LiteLLMJudge._is_meta_abstention_claim(claim_text):
                        supported_cnt += 1
                    elif verdict:
                        ungrounded_cnt += 1
                if supported_cnt + ungrounded_cnt + contradicted_cnt > 0:
                    faithfulness = LiteLLMJudge.compute_calibrated_score(
                        supported=supported_cnt,
                        ungrounded=ungrounded_cnt,
                        contradicted=contradicted_cnt,
                        mode=self.faithfulness_mode,
                        hallucination_penalty=self.hallucination_penalty,
                    )
                    proof["score"] = faithfulness
                    proof["faithfulness_mode"] = self.faithfulness_mode
            pred_spans = resolve_hallucination_spans(output, claims)
            proof["hallucination_spans"] = pred_spans
            total_claims = supported_cnt + ungrounded_cnt + contradicted_cnt
            if total_claims > 0:
                contradiction_rate = round(contradicted_cnt / total_claims, 4)
                ungrounded_rate = round(ungrounded_cnt / total_claims, 4)
            else:
                contradiction_rate = None
                ungrounded_rate = None
        else:
            pred_spans = proof.get("hallucination_spans", []) if isinstance(proof, dict) else []
            if isinstance(proof, dict) and (
                "supported_claims" in proof or "ungrounded_claims" in proof or "contradicted_claims" in proof
            ):
                supported_cnt = int(proof.get("supported_claims", 0))
                ungrounded_cnt = int(proof.get("ungrounded_claims", 0))
                contradicted_cnt = int(proof.get("contradicted_claims", 0))
            total_claims = supported_cnt + ungrounded_cnt + contradicted_cnt
            if total_claims > 0:
                contradiction_rate = round(contradicted_cnt / total_claims, 4)
                ungrounded_rate = round(ungrounded_cnt / total_claims, 4)
            else:
                contradiction_rate = None
                ungrounded_rate = None

        self.last_proof = proof
        if metadata is not None and isinstance(metadata, dict):
            metadata["faithfulness_proof"] = proof

        if "faithfulness" in self.metrics:
            scores["faithfulness"] = faithfulness
        if "claim_support_ratio" in self.metrics:
            if isinstance(proof, dict) and "claim_support_ratio" in proof:
                scores["claim_support_ratio"] = float(proof["claim_support_ratio"])
            elif total_claims > 0:
                scores["claim_support_ratio"] = round(supported_cnt / total_claims, 4)
        if "hallucination_rate" in self.metrics:
            scores["hallucination_rate"] = round(1.0 - faithfulness, 4)
        if "contradiction_rate" in self.metrics and contradiction_rate is not None:
            scores["contradiction_rate"] = contradiction_rate
        if "ungrounded_rate" in self.metrics and ungrounded_rate is not None:
            scores["ungrounded_rate"] = ungrounded_rate

        gold_spans = metadata.get("hallucination_spans") if isinstance(metadata, dict) else None
        if isinstance(gold_spans, str):
            try:
                gold_spans = json.loads(gold_spans)
            except Exception:
                gold_spans = None
        if "hallucination_span_f1" in self.metrics and isinstance(gold_spans, list):
            has_valid_gold = _has_valid_spans(gold_spans)
            span_metrics = compute_hallucination_span_f1(pred_spans, gold_spans)
            if has_valid_gold:
                scores["hallucination_span_f1"] = span_metrics["span_f1"]
            if isinstance(metadata, dict):
                metadata["hallucination_span_metrics"] = {
                    **span_metrics,
                    "has_gold_spans": has_valid_gold,
                    "empty_span_true_negative": (not has_valid_gold and len(pred_spans) == 0),
                }

        return contradiction_rate, ungrounded_rate, faithfulness

    @staticmethod
    def _populate_rag_diagnostics(
        metadata: Optional[dict[str, Any]],
        scores: dict[str, float],
        contradiction_rate: Optional[float],
        ungrounded_rate: Optional[float],
        resolved_faithfulness: Optional[float],
        context: Optional[list[str]] = None,
    ) -> None:
        """Attach structured RAGChecker-style failure diagnosis onto metadata."""
        if metadata is None or not isinstance(metadata, dict):
            return
        failure_mode = classify_rag_failure_mode(
            faithfulness=scores.get("faithfulness", resolved_faithfulness),
            context_precision=scores.get("context_precision"),
            context_recall=scores.get("context_recall"),
            contradiction_rate=contradiction_rate,
            ungrounded_rate=ungrounded_rate,
        )
        diagnostics: dict[str, Any] = {
            "failure_mode": failure_mode,
            "contradiction_rate": contradiction_rate,
            "ungrounded_rate": ungrounded_rate,
            "faithfulness": scores.get("faithfulness", resolved_faithfulness),
            "context_precision": scores.get("context_precision"),
            "context_recall": scores.get("context_recall"),
        }
        proof = metadata.get("faithfulness_proof")
        if isinstance(proof, dict) and isinstance(proof.get("claims"), list):
            breakdown = classify_contradiction_claims(proof["claims"], context, metadata)
            if breakdown is not None:
                total_claims = int(proof.get("total_claims") or len(proof["claims"]))
                diagnostics["contradiction_breakdown"] = breakdown
                diagnostics["stale_contradiction_rate"] = (
                    round(breakdown["stale_context_conflict"] / total_claims, 4)
                    if total_claims > 0
                    else 0.0
                )
                diagnostics["direct_contradiction_rate"] = (
                    round(breakdown["direct_fabrication_or_conflict"] / total_claims, 4)
                    if total_claims > 0
                    else 0.0
                )
        metadata["rag_diagnostics"] = diagnostics

    @staticmethod
    def _is_empty_output(output: Any) -> bool:
        """Return True when candidate output is empty or whitespace-only."""
        return not isinstance(output, str) or not output.strip()

    @staticmethod
    def _is_abstained_without_context(
        context_text: str, output: str, example_input: str
    ) -> bool:
        """Return True when context is empty and output is an explicit refusal/abstention."""
        if context_text != "(no context retrieved)":
            return False
        from kalibrag.evaluators.graph import is_refusal_response

        return is_refusal_response(output, example_input=example_input)

    @staticmethod
    def _empty_output_proof() -> dict[str, Any]:
        return {
            "score": 0.0,
            "claims": [],
            "total_claims": 0,
            "supported_claims": 0,
            "ungrounded_claims": 0,
            "contradicted_claims": 0,
            "claim_support_ratio": 0.0,
            "reasoning": "Empty or whitespace-only answer cannot be verified as faithful.",
        }

    def evaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, float]:
        context_text = self._prepare_context_text(context, metadata)
        empty_context = context_text == "(no context retrieved)"
        empty_output = self._is_empty_output(output)
        abstained_empty = not empty_output and self._is_abstained_without_context(
            context_text, output, example_input
        )
        scores: dict[str, float] = {}
        contradiction_rate: Optional[float] = None
        ungrounded_rate: Optional[float] = None
        resolved_faithfulness: Optional[float] = None

        needs_faithfulness = any(m in self.metrics for m in self._FAITHFULNESS_DERIVED_METRICS)
        if needs_faithfulness:
            if empty_output:
                faithfulness, proof = 0.0, self._empty_output_proof()
            elif self.extraction_mode == "decoupled":
                extract_prompt = _CLAIM_EXTRACTION_PROMPT.format(
                    question=example_input,
                    answer=output,
                )
                with judge_stage_scope("extraction"):
                    _, extract_proof = self.judge.score_with_proof(extract_prompt)
                locked_claims = _locked_claims(extract_proof)
                if locked_claims:
                    verify_prompt = _verification_prompt(example_input, context_text, locked_claims)
                    attempt_prompt = verify_prompt
                    for attempt in range(self.verification_retries + 1):
                        with judge_stage_scope("verification"):
                            faithfulness, proof = self.judge.score_with_proof(attempt_prompt)
                        try:
                            _validate_verification(locked_claims, proof)
                        except ValueError as exc:
                            if (
                                attempt < self.verification_retries
                                and str(exc).startswith("Incomplete verification:")
                            ):
                                attempt_prompt = _verification_retry_prompt(verify_prompt, locked_claims, exc)
                                continue
                            raise
                        if attempt > 0 and isinstance(proof, dict):
                            proof["verification_retried"] = True
                            proof["verification_attempts"] = attempt + 1
                        break
                    proof["extraction_mode"] = "decoupled"
                else:
                    faithfulness_prompt = _single_pass_prompt(example_input, context_text, output)
                    with judge_stage_scope("faithfulness_fallback"):
                        faithfulness, proof = self.judge.score_with_proof(faithfulness_prompt)
                    if isinstance(proof, dict):
                        proof["extraction_fallback"] = "single_pass"
            else:
                faithfulness_prompt = _single_pass_prompt(example_input, context_text, output)
                with judge_stage_scope("faithfulness"):
                    faithfulness, proof = self.judge.score_with_proof(faithfulness_prompt)
            contradiction_rate, ungrounded_rate, resolved_faithfulness = (
                self._postprocess_faithfulness(
                    output,
                    faithfulness,
                    proof,
                    metadata,
                    scores,
                    context_text=context_text,
                    example_input=example_input,
                )
            )

        if "context_precision" in self.metrics:
            if empty_context:
                scores["context_precision"] = 0.0
            else:
                with judge_stage_scope("context_precision"):
                    scores["context_precision"] = self.judge.score(
                        _CONTEXT_PRECISION_PROMPT.format(question=example_input, context=context_text)
                    )

        if "context_recall" in self.metrics and reference:
            if empty_context:
                scores["context_recall"] = 0.0
            else:
                with judge_stage_scope("context_recall"):
                    scores["context_recall"] = self.judge.score(
                        _CONTEXT_RECALL_PROMPT.format(
                            question=example_input, reference=reference, context=context_text
                        )
                    )

        if "answer_relevancy" in self.metrics:
            if empty_output:
                scores["answer_relevancy"] = 0.0
            elif abstained_empty:
                scores["answer_relevancy"] = 1.0
            else:
                with judge_stage_scope("answer_relevancy"):
                    scores["answer_relevancy"] = self.judge.score(
                        _ANSWER_RELEVANCY_PROMPT.format(question=example_input, answer=output)
                    )

        if "answer_correctness" in self.metrics and reference:
            if empty_output:
                scores["answer_correctness"] = 0.0
            else:
                with judge_stage_scope("answer_correctness"):
                    corr_score, corr_proof = self.judge.score_with_proof(
                        _ANSWER_CORRECTNESS_PROMPT.format(
                            question=example_input, reference=reference, answer=output
                        )
                    )
                scores["answer_correctness"] = corr_score
                corr_reasoning = _extract_reasoning(corr_proof)
                if corr_reasoning and isinstance(metadata, dict):
                    metadata["answer_correctness_reasoning"] = corr_reasoning

        self._populate_rag_diagnostics(
            metadata,
            scores,
            contradiction_rate,
            ungrounded_rate,
            resolved_faithfulness,
            context=context,
        )
        return scores

    async def aevaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, float]:
        context_text = self._prepare_context_text(context, metadata)
        empty_context = context_text == "(no context retrieved)"
        empty_output = self._is_empty_output(output)
        abstained_empty = not empty_output and self._is_abstained_without_context(
            context_text, output, example_input
        )
        scores: dict[str, float] = {}
        contradiction_rate: Optional[float] = None
        ungrounded_rate: Optional[float] = None
        resolved_faithfulness: Optional[float] = None

        needs_faithfulness = any(m in self.metrics for m in self._FAITHFULNESS_DERIVED_METRICS)
        if needs_faithfulness:
            if empty_output:
                faithfulness, proof = 0.0, self._empty_output_proof()
            elif self.extraction_mode == "decoupled":
                extract_prompt = _CLAIM_EXTRACTION_PROMPT.format(
                    question=example_input,
                    answer=output,
                )
                with judge_stage_scope("extraction"):
                    _, extract_proof = await self.judge.ascore_with_proof(extract_prompt)
                locked_claims = _locked_claims(extract_proof)
                if locked_claims:
                    verify_prompt = _verification_prompt(example_input, context_text, locked_claims)
                    attempt_prompt = verify_prompt
                    for attempt in range(self.verification_retries + 1):
                        with judge_stage_scope("verification"):
                            faithfulness, proof = await self.judge.ascore_with_proof(attempt_prompt)
                        try:
                            _validate_verification(locked_claims, proof)
                        except ValueError as exc:
                            if (
                                attempt < self.verification_retries
                                and str(exc).startswith("Incomplete verification:")
                            ):
                                attempt_prompt = _verification_retry_prompt(verify_prompt, locked_claims, exc)
                                continue
                            raise
                        if attempt > 0 and isinstance(proof, dict):
                            proof["verification_retried"] = True
                            proof["verification_attempts"] = attempt + 1
                        break
                    proof["extraction_mode"] = "decoupled"
                else:
                    faithfulness_prompt = _single_pass_prompt(example_input, context_text, output)
                    with judge_stage_scope("faithfulness_fallback"):
                        faithfulness, proof = await self.judge.ascore_with_proof(faithfulness_prompt)
                    if isinstance(proof, dict):
                        proof["extraction_fallback"] = "single_pass"
            else:
                faithfulness_prompt = _single_pass_prompt(example_input, context_text, output)
                with judge_stage_scope("faithfulness"):
                    faithfulness, proof = await self.judge.ascore_with_proof(faithfulness_prompt)
            contradiction_rate, ungrounded_rate, resolved_faithfulness = (
                self._postprocess_faithfulness(
                    output,
                    faithfulness,
                    proof,
                    metadata,
                    scores,
                    context_text=context_text,
                    example_input=example_input,
                )
            )

        if "context_precision" in self.metrics:
            if empty_context:
                scores["context_precision"] = 0.0
            else:
                with judge_stage_scope("context_precision"):
                    scores["context_precision"] = await self.judge.ascore(
                        _CONTEXT_PRECISION_PROMPT.format(question=example_input, context=context_text)
                    )

        if "context_recall" in self.metrics and reference:
            if empty_context:
                scores["context_recall"] = 0.0
            else:
                with judge_stage_scope("context_recall"):
                    scores["context_recall"] = await self.judge.ascore(
                        _CONTEXT_RECALL_PROMPT.format(
                            question=example_input, reference=reference, context=context_text
                        )
                    )

        if "answer_relevancy" in self.metrics:
            if empty_output:
                scores["answer_relevancy"] = 0.0
            elif abstained_empty:
                scores["answer_relevancy"] = 1.0
            else:
                with judge_stage_scope("answer_relevancy"):
                    scores["answer_relevancy"] = await self.judge.ascore(
                        _ANSWER_RELEVANCY_PROMPT.format(question=example_input, answer=output)
                    )

        if "answer_correctness" in self.metrics and reference:
            if empty_output:
                scores["answer_correctness"] = 0.0
            else:
                with judge_stage_scope("answer_correctness"):
                    corr_score, corr_proof = await self.judge.ascore_with_proof(
                        _ANSWER_CORRECTNESS_PROMPT.format(
                            question=example_input, reference=reference, answer=output
                        )
                    )
                scores["answer_correctness"] = corr_score
                corr_reasoning = _extract_reasoning(corr_proof)
                if corr_reasoning and isinstance(metadata, dict):
                    metadata["answer_correctness_reasoning"] = corr_reasoning

        self._populate_rag_diagnostics(
            metadata,
            scores,
            contradiction_rate,
            ungrounded_rate,
            resolved_faithfulness,
            context=context,
        )
        return scores
