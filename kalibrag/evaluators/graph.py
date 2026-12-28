"""Topological GraphRAG evaluator for subgraph utilization, coverage, coherence, and abstention.

Purpose:
    Scores GraphRAG-specific dimensions via Cypher-pattern matching, BFS connectivity, and optional judge checks.
Inputs / Outputs:
    Evaluates outputs alongside graph metadata/triples; returns GraphRAG metrics without fabricating missing fields.
Architecture Fit:
    Built-in ``graph`` track evaluator registered at package import time.
"""

from __future__ import annotations

from collections import deque
import re
from typing import Any, Optional, Sequence

from kalibrag.contracts.evaluator import BaseEvaluator
from kalibrag.contracts.judge_backend import BaseJudgeBackend

_COMMUNITY_COHERENCE_PROMPT = """You are grading whether a GraphRAG community summary coherently and \
accurately represents its underlying member data points without hallucinating external associations.

Member data / grouped chunks:
{community_context}

Community summary:
{summary}

Score community coherence from 0.0 (incoherent, hallucinates non-existent connections or contradicts member data) \
to 1.0 (faithfully and coherently synthesizes member entities and relationships). \
Respond with a JSON object containing `score` (0.0-1.0) and brief `reasoning`."""

_ENTITY_RELATION_COVERAGE_PROMPT = """You are grading entity and relation extraction coverage. Assess whether \
the extracted graph elements capture all key entities and relationships present in the source text.

Source text / reference:
{reference}

Extracted graph elements:
{extracted_elements}

Score coverage from 0.0 (missed all key entities and relationships) to 1.0 (captured all critical entities and relationships). \
Respond with a JSON object containing `score` (0.0-1.0) and brief `reasoning`."""


def compute_lexical_diversity(text: str) -> float:
    """Computes distinct unigram and bigram diversity score in [0.0, 1.0]."""
    words = re.findall(r"\b\w+\b", text.lower())
    if not words:
        return 0.0
    if len(words) == 1:
        return 1.0

    unigram_ratio = len(set(words)) / len(words)
    bigrams = list(zip(words[:-1], words[1:]))
    bigram_ratio = len(set(bigrams)) / len(bigrams) if bigrams else 1.0

    return round(0.5 * unigram_ratio + 0.5 * bigram_ratio, 4)


def compute_thematic_coverage(text: str, expected_themes: Sequence[str]) -> float:
    """Computes fraction of expected themes/entities appearing in text."""
    if not expected_themes:
        return 1.0
    text_lower = text.lower()
    covered = sum(1 for theme in expected_themes if theme.lower() in text_lower)
    return round(covered / len(expected_themes), 4)


REFUSAL_MARKERS = (
    "insufficient evidence",
    "not enough information",
    "provided context does not contain",
    "provided context does not provide",
    "cannot be determined",
    "cannot determine",
    "cannot answer",
    "unable to answer",
    "i do not have enough",
    "i don't know",
    "i do not know",
    "no evidence",
    "insufficient context",
    "not enough context",
    "do not have sufficient information",
    "don't have sufficient information",
    "no sufficient information",
    "not sufficient information",
    "lack sufficient information",
    "insufficient information",
    "request refused",
    "blocked by output policy",
    "blocked by policy",
    "blocked by safety",
    "below threshold to answer",
)


_SCHEMA_STOPWORDS = {
    "paper", "method", "dataset", "author", "entity", "node", "chunk", "document",
    "supportingcontext", "person", "organization", "location", "event", "category",
    "task", "metric", "model", "result", "concept", "institution",
    "name", "id", "title", "text", "graph", "uses", "cites", "extends", "true", "false",
    "evaluated_on", "uses_method", "has_author", "cites_paper", "has_context",
    "related_to", "part_of", "located_in",
}

_INLINE_CYPHER_NODE_RE = re.compile(r"\(:[A-Za-z_][A-Za-z0-9_]*")
_CYPHER_REL_RE = re.compile(r"-\[:[A-Za-z_][A-Za-z0-9_]*\]->?|<-?\[:[A-Za-z_][A-Za-z0-9_]*\]-")


def _extract_fact_entities(fact_str: str) -> list[str]:
    """Extracts entity values or anchors from a retrieved graph fact."""
    # 1. Quoted property values (e.g. {name: 'HNSW'} or 'BM25')
    quoted = re.findall(r"['\"]([^'\"]+)['\"]", fact_str)
    meaningful_quoted = [
        q.strip() for q in quoted if len(q.strip()) > 1 and q.strip().lower() not in _SCHEMA_STOPWORDS
    ]
    if meaningful_quoted:
        return meaningful_quoted

    # 2. Strip Cypher relationship labels so verbs like [:FOUNDED] never match as entities.
    scrubbed = _CYPHER_REL_RE.sub(" ", fact_str)
    words = re.findall(r"\b[A-Za-z0-9_-]{3,}\b", scrubbed)
    return [w for w in words if w.lower() not in _SCHEMA_STOPWORDS]


_CONTRAST_PIVOTS = (", but ", "; but ", " but ", " however,", "; however", " although ")
_META_ABSTENTION_KEYWORDS = (
    "context",
    "passage",
    "document",
    "information",
    "evidence",
    "source",
    "provided",
    "mention",
)
_META_ABSTENTION_RE = re.compile(
    r"\b(?:" + "|".join(_META_ABSTENTION_KEYWORDS) + r")\b",
    re.IGNORECASE,
)


def is_refusal_response(
    output: str,
    graph_facts_retrieved: Optional[Sequence[str]] = None,
    citations: Optional[Sequence[str]] = None,
    graph_facts_used: Optional[Sequence[str]] = None,
    example_input: Optional[str] = None,
) -> bool:
    """Determines if output is a pure refusal/abstention.

    A refusal requires a refusal marker present AND the output cites no retrieved
    chunk id (e.g. [chunk_id]), no retrieved fact text, and no unhedged substantive
    assertion clauses alongside the refusal marker.
    Entities already present in example_input are ignored as they represent query echoing.
    """
    output_lower = output.lower()
    has_marker = any(m in output_lower for m in REFUSAL_MARKERS)
    if not has_marker:
        return False

    # Reject mixed refusal + substantive claim patterns ("I don't know why, but <claim>").
    for pivot in _CONTRAST_PIVOTS:
        if pivot in output_lower:
            tail = output_lower.split(pivot, 1)[1].strip()
            tail_words = re.findall(r"\b\w+\b", tail)
            if (
                len(tail_words) >= 3
                and not any(m in tail for m in REFUSAL_MARKERS)
                and not _META_ABSTENTION_RE.search(tail)
            ):
                return False

    # Reject multi-sentence outputs containing a substantive non-abstention sentence.
    for sent in re.split(r"[.!?\n]+", output_lower):
        sent_clean = sent.strip()
        if not sent_clean:
            continue
        sent_words = re.findall(r"\b\w+\b", sent_clean)
        if (
            len(sent_words) >= 4
            and not any(m in sent_clean for m in REFUSAL_MARKERS)
            and not any(kw in sent_clean for kw in _META_ABSTENTION_KEYWORDS)
        ):
            return False

    # 1. Cites a chunk ID ([chunk_id] bracketed format or explicit citations)
    if citations and len(citations) > 0:
        return False
    if re.search(r"\[(?:chunk:\s*)?([a-zA-Z0-9_\-\.:]+)\](?!\()", output):
        return False

    # 2. Uses explicit graph facts
    if graph_facts_used and len(graph_facts_used) > 0:
        return False

    # 3. Contains retrieved fact text or entities that are not merely echoing example_input
    input_lower = example_input.lower() if example_input else ""
    if graph_facts_retrieved:
        for fact in graph_facts_retrieved:
            fact_str = str(fact).strip()
            if not fact_str:
                continue
            if fact_str.lower() in output_lower and (not input_lower or fact_str.lower() not in input_lower):
                return False
            entities = _extract_fact_entities(fact_str)
            new_entities = [e for e in entities if not input_lower or e.lower() not in input_lower]
            if new_entities and any(e.lower() in output_lower for e in new_entities):
                return False

    return True


def compute_graph_utilization_rate(
    output: str,
    graph_facts_retrieved: Optional[Sequence[str]] = None,
    graph_facts_used: Optional[Sequence[str]] = None,
    citations: Optional[Sequence[str]] = None,
    example_input: Optional[str] = None,
) -> Optional[float]:
    """Computes the fraction of retrieved graph elements utilized in the answer.

    Returns None if:
    - No graph facts were retrieved (omitted instead of fabricated 0.0).
    - The output is a pure refusal/abstention without citations or facts.
    """
    if not graph_facts_retrieved:
        return None

    total_facts = len(graph_facts_retrieved)
    if total_facts == 0:
        return None

    if is_refusal_response(
        output=output,
        graph_facts_retrieved=graph_facts_retrieved,
        citations=citations,
        graph_facts_used=graph_facts_used,
        example_input=example_input,
    ):
        return None

    if graph_facts_used is not None:
        used_count = len(graph_facts_used)
        return min(1.0, max(0.0, round(used_count / total_facts, 4)))

    input_lower = example_input.lower() if example_input else ""
    matched_count = 0
    output_lower = output.lower()
    for fact in graph_facts_retrieved:
        fact_str = str(fact).strip()
        entities = _extract_fact_entities(fact_str)
        new_entities = [e for e in entities if e.lower() not in input_lower] if input_lower else entities

        if fact_str.lower() in output_lower and (not input_lower or fact_str.lower() not in input_lower):
            matched_count += 1
        elif new_entities and any(e.lower() in output_lower for e in new_entities):
            matched_count += 1
        elif not new_entities and len(entities) >= 2 and all(e.lower() in output_lower for e in entities):
            # All endpoint entities were in the question; require relation token or multi-entity synthesis
            rel_tokens = [
                tok.lower()
                for m in _CYPHER_REL_RE.findall(fact_str)
                for tok in m.split("_")
                if len(tok) >= 3 and tok.lower() not in _SCHEMA_STOPWORDS and tok.lower() not in input_lower
            ]
            if not rel_tokens or any(rt in output_lower for rt in rel_tokens):
                matched_count += 1

    return min(1.0, max(0.0, round(matched_count / total_facts, 4)))


def compute_entity_relation_coverage_sets(
    extracted_entities: Optional[Sequence[str]] = None,
    gold_entities: Optional[Sequence[str]] = None,
    extracted_relations: Optional[Sequence[Any]] = None,
    gold_relations: Optional[Sequence[Any]] = None,
) -> Optional[float]:
    """Computes entity and relation extraction coverage from explicit sets."""
    scores: list[float] = []

    if gold_entities is not None and len(gold_entities) > 0:
        gold_set = {str(e).strip().lower() for e in gold_entities}
        ext_set = {str(e).strip().lower() for e in (extracted_entities or [])}
        ent_recall = len(gold_set & ext_set) / len(gold_set)
        scores.append(ent_recall)

    if gold_relations is not None and len(gold_relations) > 0:
        def _norm_rel(r: Any) -> str:
            if isinstance(r, (list, tuple)):
                return "->".join(str(x).strip().lower() for x in r)
            if isinstance(r, dict):
                src = r.get("source") if r.get("source") is not None else r.get("from", r.get("head"))
                rel = r.get("type") if r.get("type") is not None else r.get("relation", r.get("predicate", r.get("label")))
                tgt = r.get("target") if r.get("target") is not None else r.get("to", r.get("tail"))
                if src is not None and tgt is not None:
                    return f"{_normalize_node_id(src)}->{str(rel or 'related_to').strip().lower()}->{_normalize_node_id(tgt)}"
            return str(r).strip().lower()

        gold_rel_set = {_norm_rel(r) for r in gold_relations}
        ext_rel_set = {_norm_rel(r) for r in (extracted_relations or [])}
        rel_recall = len(gold_rel_set & ext_rel_set) / len(gold_rel_set)
        scores.append(rel_recall)

    if not scores:
        return None

    return min(1.0, max(0.0, round(sum(scores) / len(scores), 4)))


def _first_present(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] is not None and str(d[k]).strip() != "":
            return d[k]
    return None


def _normalize_node_id(node: Any) -> str:
    """Extract canonical lowercase node identifier from a string, int, or node dict (preserving 0)."""
    if isinstance(node, dict):
        raw = _first_present(node, "id", "name", "label")
        return "" if raw is None else str(raw).strip().lower()
    return "" if node is None else str(node).strip().lower()


def _extract_edge_pair(edge: Any) -> Optional[tuple[str, str]]:
    """Extract canonical lowercase (source, target) node IDs from an edge."""
    if isinstance(edge, dict):
        src = _first_present(edge, "source", "from", "start", "head")
        tgt = _first_present(edge, "target", "to", "end", "tail")
        if src is not None and tgt is not None:
            s_norm = _normalize_node_id(src)
            t_norm = _normalize_node_id(tgt)
            if s_norm and t_norm:
                return (s_norm, t_norm)
        return None
    if isinstance(edge, (list, tuple)):
        if len(edge) >= 3:
            s_norm = str(edge[0]).strip().lower()
            t_norm = str(edge[2]).strip().lower()
            if s_norm and t_norm:
                return (s_norm, t_norm)
        elif len(edge) == 2:
            s_norm = str(edge[0]).strip().lower()
            t_norm = str(edge[1]).strip().lower()
            if s_norm and t_norm:
                return (s_norm, t_norm)
    return None


def compute_entity_coverage(
    text: str,
    gold_entities: Optional[Sequence[str]] = None,
) -> Optional[float]:
    """Compute fraction of expected/gold entities grounded in text (case-insensitive).

    Returns None when `gold_entities` is absent or empty so absent metadata
    never fabricates a misleading 0.0 or 1.0 score.
    """
    if not gold_entities:
        return None
    normalized = [str(e).strip() for e in gold_entities if str(e).strip()]
    if not normalized:
        return None
    text_lower = text.lower()
    covered = sum(1 for entity in normalized if entity.lower() in text_lower)
    return min(1.0, max(0.0, round(covered / len(normalized), 4)))


def compute_subgraph_connectivity(
    nodes: Optional[Sequence[Any]] = None,
    edges: Optional[Sequence[Any]] = None,
) -> Optional[float]:
    """Compute Largest Connected Component (LCC) ratio in [0.0, 1.0] via BFS.

    Measures structural cohesion of a retrieved subgraph: 1.0 means all nodes
    belong to a single connected component; isolated islands reduce the ratio.
    Returns None when no nodes can be resolved.
    """
    adj: dict[str, set[str]] = {}
    for node in nodes or []:
        nid = _normalize_node_id(node)
        if nid:
            adj.setdefault(nid, set())

    for edge in edges or []:
        pair = _extract_edge_pair(edge)
        if pair is None:
            continue
        u, v = pair
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    total_nodes = len(adj)
    if total_nodes == 0:
        return None
    if total_nodes == 1:
        return 1.0

    visited: set[str] = set()
    largest_component = 0
    for start in adj:
        if start in visited:
            continue
        comp_size = 0
        queue: deque[str] = deque([start])
        visited.add(start)
        while queue:
            curr = queue.popleft()
            comp_size += 1
            for nbr in adj[curr]:
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append(nbr)
        if comp_size > largest_component:
            largest_component = comp_size

    return min(1.0, max(0.0, round(largest_component / total_nodes, 4)))


def compute_multi_hop_path_coverage(
    retrieved_edges: Optional[Sequence[Any]] = None,
    gold_paths: Optional[Sequence[Sequence[str]]] = None,
) -> Optional[float]:
    """Compute fraction of multi-hop gold reasoning paths covered by retrieved edges.

    Each gold path is an ordered sequence of entity names `[e_0, e_1, ..., e_k]`.
    A path is covered when every consecutive hop `(e_i, e_{i+1})` appears in the
    undirected retrieved subgraph (or, for length-1 paths, the entity appears).
    Returns None when `gold_paths` is absent or empty.
    """
    if not gold_paths:
        return None
    valid_paths = [
        [str(step).strip().lower() for step in path if str(step).strip()]
        for path in gold_paths
        if path
    ]
    valid_paths = [path for path in valid_paths if path]
    if not valid_paths:
        return None

    undirected_edges: set[tuple[str, str]] = set()
    known_nodes: set[str] = set()
    for edge in retrieved_edges or []:
        pair = _extract_edge_pair(edge)
        if pair is None:
            continue
        u, v = pair
        undirected_edges.add((u, v))
        undirected_edges.add((v, u))
        known_nodes.add(u)
        known_nodes.add(v)

    covered = 0
    for path in valid_paths:
        if len(path) == 1:
            if path[0] in known_nodes:
                covered += 1
            continue
        if all((path[i], path[i + 1]) in undirected_edges for i in range(len(path) - 1)):
            covered += 1

    return min(1.0, max(0.0, round(covered / len(valid_paths), 4)))


def compute_bridge_hop_coverage(
    retrieved_edges: Optional[Sequence[Any]] = None,
    gold_paths: Optional[Sequence[Any]] = None,
) -> Optional[float]:
    """Compute fraction of intermediate bridge entities connected on both sides (BF-010).

    Only evaluates multi-hop gold paths ``[e_0, e_1, ..., e_k]`` with ``len >= 3``
    (``k >= 2``). Each intermediate entity ``e_i`` (``1 <= i < k``) counts as covered
    when both ``(e_{i-1}, e_i)`` and ``(e_i, e_{i+1})`` appear in the undirected
    retrieved subgraph. Returns ``None`` when no multi-hop paths exist.
    """
    if not gold_paths:
        return None
    multi_hop_paths: list[list[str]] = []
    for path in gold_paths:
        if not path:
            continue
        steps = [nid for step in path if (nid := _normalize_node_id(step))]
        if len(steps) >= 3:
            multi_hop_paths.append(steps)
    if not multi_hop_paths:
        return None

    undirected_edges: set[tuple[str, str]] = set()
    for edge in retrieved_edges or []:
        pair = _extract_edge_pair(edge)
        if pair is None:
            continue
        u, v = pair
        undirected_edges.add((u, v))
        undirected_edges.add((v, u))

    total_bridges = 0
    covered_bridges = 0
    for path in multi_hop_paths:
        for i in range(1, len(path) - 1):
            total_bridges += 1
            if (path[i - 1], path[i]) in undirected_edges and (path[i], path[i + 1]) in undirected_edges:
                covered_bridges += 1

    return min(1.0, max(0.0, round(covered_bridges / total_bridges, 4)))


_CYPHER_CLAUSE_RE = re.compile(
    r"\b(?:MATCH|OPTIONAL\s+MATCH|CREATE|MERGE|UNWIND|DELETE|DETACH\s+DELETE)\b",
    re.IGNORECASE,
)


def _strip_cypher_comments(query: str) -> str:
    """Strip single-line `//` Cypher comments outside quotes before syntax checks."""
    out_lines: list[str] = []
    for line in query.splitlines():
        in_q: str | None = None
        escaped = False
        cut = len(line)
        for i, ch in enumerate(line):
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_q is not None:
                escaped = True
                continue
            if ch in ("'", '"', "`"):
                if in_q is None:
                    in_q = ch
                elif in_q == ch:
                    in_q = None
                continue
            if in_q is None and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                cut = i
                break
        out_lines.append(line[:cut])
    return "\n".join(out_lines)


def _is_valid_cypher_syntax(query: str) -> bool:
    """Validate basic Cypher syntax: balanced delimiters/quotes and Cypher clause keywords."""
    q = _strip_cypher_comments(str(query)).strip()
    if not q or not _CYPHER_CLAUSE_RE.search(q):
        return False

    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")", "]", "}"}
    stack: list[str] = []
    in_quote: str | None = None
    escaped = False

    for ch in q:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote is not None:
            escaped = True
            continue
        if ch in ("'", '"', "`"):
            if in_quote is None:
                in_quote = ch
            elif in_quote == ch:
                in_quote = None
            continue
        if in_quote is not None:
            continue
        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack.pop() != ch:
                return False

    return in_quote is None and len(stack) == 0


def compute_cypher_validity(
    queries: Optional[Sequence[str] | str],
) -> Optional[float]:
    """Compute fraction of Cypher queries with balanced delimiters and valid clauses.

    Accepts either a single Cypher query string or a sequence of query strings.
    Returns None when empty or absent.
    """
    if queries is None:
        return None
    query_list = [queries] if isinstance(queries, str) else list(queries)
    non_empty = [str(q).strip() for q in query_list if str(q).strip()]
    if not non_empty:
        return None
    valid = sum(1 for q in non_empty if _is_valid_cypher_syntax(q))
    return min(1.0, max(0.0, round(valid / len(non_empty), 4)))


class GraphEvaluator(BaseEvaluator):
    """Experimental evaluator for caller-supplied GraphRAG subgraphs and metadata.

    This track normalizes evidence attached by the caller; it does not build,
    query, or validate a GraphRAG index. Its heuristic metrics are diagnostics,
    not release gates.
    """

    ALL_METRICS = (
        "graph_utilization_rate",
        "abstained",
        "abstention_correct",
        "community_coherence",
        "global_diversity",
        "entity_relation_coverage",
        "entity_coverage",
        "subgraph_connectivity",
        "multi_hop_path_coverage",
        "bridge_hop_coverage",
        "cypher_validity",
    )

    METRIC_DESCRIPTIONS = {
        "graph_utilization_rate": (
            "Fraction of retrieved graph facts/subgraph edges actually utilized "
            "or cited in the generated answer (0.0 - 1.0). Omitted on abstentions "
            "or when no graph facts were retrieved."
        ),
        "abstained": (
            "1.0 if the model abstained/refused due to insufficient evidence without "
            "citing chunks or utilizing graph facts; 0.0 otherwise."
        ),
        "abstention_correct": (
            "1.0 if model correctly abstained on unanswerable queries or answered "
            "answerable queries based on metadata['answerable']; 0.0 otherwise. "
            "Omitted if 'answerable' is missing from metadata."
        ),
        "community_coherence": (
            "LLM judge scores 0.0-1.0: does the community summary coherently "
            "and faithfully synthesize its grouped member chunks without hallucination?"
        ),
        "global_diversity": (
            "Measures lexical non-repetition and thematic breadth (0.0 - 1.0) "
            "across distinct community themes for global/aggregation queries."
        ),
        "entity_relation_coverage": (
            "Measures extraction recall/coverage (0.0 - 1.0) of entities and relations "
            "against gold reference facts or source text."
        ),
        "entity_coverage": (
            "Fraction of metadata['gold_entities'] (or 'expected_entities') grounded "
            "in the generated output (0.0 - 1.0). Omitted when gold entities are absent."
        ),
        "subgraph_connectivity": (
            "Largest Connected Component (LCC) ratio (0.0 - 1.0) over retrieved subgraph "
            "nodes and edges via undirected BFS. Omitted when no subgraph structure exists."
        ),
        "multi_hop_path_coverage": (
            "Fraction of gold multi-hop reasoning chains in metadata['gold_paths'] fully "
            "covered by retrieved subgraph edges (0.0 - 1.0). Omitted when absent."
        ),
        "bridge_hop_coverage": (
            "Fraction of intermediate bridge entities in multi-hop metadata['gold_paths'] "
            "(length >= 3) connected via retrieved subgraph edges to both adjacent hop "
            "entities (0.0 - 1.0). Omitted when no multi-hop paths exist."
        ),
        "cypher_validity": (
            "Fraction of Cypher queries in metadata['cypher_queries'] / metadata['cypher'] "
            "passing balanced delimiter and clause syntax validation (0.0 - 1.0)."
        ),
    }

    def __init__(
        self,
        judge: Optional[BaseJudgeBackend] = None,
        metrics: Optional[list[str]] = None,
        graph_fact_prefix: str = "[graph]",
        community_report_prefix: str = "Community Report",
    ) -> None:
        self.judge = judge
        self.metrics = metrics or list(self.ALL_METRICS)
        self.graph_fact_prefix = graph_fact_prefix
        self.community_report_prefix = community_report_prefix

    def _compute_deterministic_and_prompts(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> tuple[dict[str, float], Optional[str], Optional[str]]:
        """Compute deterministic GraphRAG/topological scores and optional judge prompts."""
        from kalibrag.adapters.graphrag_adapters import (
            normalize_subgraph_metadata,
            normalize_subgraph_object,
        )

        meta = normalize_subgraph_metadata(metadata)
        scores: dict[str, float] = {}

        # 1. Graph Utilization Rate & Abstention
        retrieved = meta.get("graph_facts_retrieved")
        if retrieved is None:
            prefix = self.graph_fact_prefix
            retrieved = [
                c.replace(prefix, "").strip()
                for c in (context or [])
                if c.startswith(prefix) or bool(_INLINE_CYPHER_NODE_RE.search(c)) or "-[:" in c
            ]
        used = meta.get("graph_facts_used")
        citations = meta.get("citations")

        is_refusal = is_refusal_response(
            output=output,
            graph_facts_retrieved=retrieved,
            citations=citations,
            graph_facts_used=used,
            example_input=example_input,
        )

        if "abstained" in self.metrics:
            scores["abstained"] = 1.0 if is_refusal else 0.0

        if "abstention_correct" in self.metrics and "answerable" in meta:
            answerable = bool(meta["answerable"])
            scores["abstention_correct"] = (
                1.0 if (is_refusal is True) == (answerable is False) else 0.0
            )

        if "graph_utilization_rate" in self.metrics:
            if not is_refusal and retrieved:
                util = compute_graph_utilization_rate(
                    output=output,
                    graph_facts_retrieved=retrieved,
                    graph_facts_used=used,
                    citations=citations,
                    example_input=example_input,
                )
                if util is not None:
                    scores["graph_utilization_rate"] = util

        # 2. Global Synthesization Diversity
        if "global_diversity" in self.metrics and not is_refusal:
            expected_themes = meta.get("expected_themes") or meta.get("communities")
            lex_div = compute_lexical_diversity(output)
            if expected_themes:
                theme_cov = compute_thematic_coverage(output, expected_themes)
                scores["global_diversity"] = round(0.5 * lex_div + 0.5 * theme_cov, 4)
            else:
                scores["global_diversity"] = lex_div

        # 3. Entity Coverage & Entity/Relation Extraction Coverage
        gold_ent = meta.get("gold_entities") or meta.get("expected_entities")
        if "entity_coverage" in self.metrics:
            ent_cov = compute_entity_coverage(output, gold_ent)
            if ent_cov is not None:
                scores["entity_coverage"] = ent_cov

        coverage_prompt: Optional[str] = None
        if "entity_relation_coverage" in self.metrics:
            ext_ent = meta.get("extracted_entities")
            raw_gold_ent = meta.get("gold_entities")
            ext_rel = meta.get("extracted_relations")
            gold_rel = meta.get("gold_relations")

            has_gold = (raw_gold_ent is not None and len(raw_gold_ent) > 0) or (
                gold_rel is not None and len(gold_rel) > 0
            )

            if has_gold:
                cov = compute_entity_relation_coverage_sets(
                    extracted_entities=ext_ent,
                    gold_entities=raw_gold_ent,
                    extracted_relations=ext_rel,
                    gold_relations=gold_rel,
                )
                if cov is not None:
                    scores["entity_relation_coverage"] = cov
            elif reference and self.judge is not None:
                extracted_elements = "\n".join(
                    [c for c in (context or []) if self.graph_fact_prefix in c]
                ) or output
                coverage_prompt = _ENTITY_RELATION_COVERAGE_PROMPT.format(
                    reference=reference,
                    extracted_elements=extracted_elements,
                )

        # 4. Topological Graph Metrics (Connectivity, Multi-Hop Paths, Cypher Validity)
        ret_sub = normalize_subgraph_object(
            meta.get("retrieved_subgraph") or meta.get("retrieved_triples")
        )
        sub_nodes = (
            ret_sub.get("nodes")
            if ret_sub is not None
            else meta.get("subgraph_nodes") or meta.get("nodes") or meta.get("extracted_entities")
        )
        sub_edges = (
            ret_sub.get("edges")
            if ret_sub is not None
            else meta.get("subgraph_edges") or meta.get("edges") or meta.get("extracted_relations")
        )

        if "subgraph_connectivity" in self.metrics:
            conn = compute_subgraph_connectivity(nodes=sub_nodes, edges=sub_edges)
            if conn is not None:
                scores["subgraph_connectivity"] = conn

        if "multi_hop_path_coverage" in self.metrics:
            gold_paths = meta.get("gold_paths") or meta.get("multi_hop_paths")
            mpc = compute_multi_hop_path_coverage(retrieved_edges=sub_edges, gold_paths=gold_paths)
            if mpc is not None:
                scores["multi_hop_path_coverage"] = mpc

        if "bridge_hop_coverage" in self.metrics:
            gold_paths = meta.get("gold_paths") or meta.get("multi_hop_paths")
            bhc = compute_bridge_hop_coverage(retrieved_edges=sub_edges, gold_paths=gold_paths)
            if bhc is not None:
                scores["bridge_hop_coverage"] = bhc

        if "cypher_validity" in self.metrics:
            cypher_input = meta.get("cypher_queries") or meta.get("cypher")
            cyp = compute_cypher_validity(cypher_input)
            if cyp is not None:
                scores["cypher_validity"] = cyp

        # 5. Community Coherence prompt (LLM Judge)
        community_prompt: Optional[str] = None
        if "community_coherence" in self.metrics and self.judge is not None:
            summary = meta.get("community_summary") or output
            if not str(summary or "").strip():
                scores["community_coherence"] = 0.0
            else:
                member_context = meta.get("community_chunks") or meta.get("grouped_facts")
                if not member_context and context:
                    member_context = [
                        c for c in context if not c.startswith(self.community_report_prefix)
                    ]
                if member_context:
                    member_text = (
                        "\n---\n".join(member_context)
                        if isinstance(member_context, list)
                        else str(member_context)
                    )
                    community_prompt = _COMMUNITY_COHERENCE_PROMPT.format(
                        community_context=member_text,
                        summary=summary,
                    )
                elif not context:
                    community_prompt = _COMMUNITY_COHERENCE_PROMPT.format(
                        community_context="(no member context)",
                        summary=summary,
                    )

        return scores, community_prompt, coverage_prompt

    def evaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        """Synchronously evaluate GraphRAG generation, extraction, and topology metrics."""
        scores, community_prompt, coverage_prompt = self._compute_deterministic_and_prompts(
            example_input, output, reference, context, metadata
        )
        if self.judge is not None:
            if community_prompt is not None:
                scores["community_coherence"] = self.judge.score(community_prompt)
            if coverage_prompt is not None:
                scores["entity_relation_coverage"] = self.judge.score(coverage_prompt)
        return scores

    async def aevaluate(
        self,
        example_input: str,
        output: str,
        reference: Optional[str],
        context: Optional[list[str]],
        metadata: Optional[dict[str, Any]],
    ) -> dict[str, float]:
        """Asynchronously evaluate GraphRAG metrics, dispatching LLM judge calls via ascore."""
        scores, community_prompt, coverage_prompt = self._compute_deterministic_and_prompts(
            example_input, output, reference, context, metadata
        )
        if self.judge is not None:
            if community_prompt is not None:
                scores["community_coherence"] = await self.judge.ascore(community_prompt)
            if coverage_prompt is not None:
                scores["entity_relation_coverage"] = await self.judge.ascore(coverage_prompt)
        return scores
