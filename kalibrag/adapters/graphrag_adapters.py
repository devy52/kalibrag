"""Universal GraphRAG subgraph and triple adapters for KalibRAG.

Purpose:
    Experimental: normalizes caller-attached GraphRAG outputs (not live indexes;
    Microsoft GraphRAG Parquet/DataFrame records,
    Neo4j / LangChain `GraphDocument` node & relationship records, and RDF `(s, p, o)` triples)
    into KalibRAG's canonical `nodes`, `edges`, `graph_facts`, `entities`, and `relations` structures.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional


def _clean_label(val: Any) -> str:
    return str(val).strip() if val is not None else ""


def _format_cypher_fact(head: str, rel: str, tail: str) -> str:
    rel_norm = rel.strip().upper().replace(" ", "_") or "RELATED_TO"
    return f"(:{head})-[:{rel_norm}]->(:{tail})"


def from_triples(triples: Iterable[Any]) -> dict[str, Any]:
    """Convert `(head, relation, tail)` tuples/lists or dicts into a canonical subgraph dict.

    Supported element shapes:
      - 3-tuples or 3-element lists: `("Alan Turing", "WORKED_AT", "Bletchley Park")`
      - Dicts with keys `(head|source|subject, relation|type|predicate, tail|target|object)`
    """
    nodes_by_id: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    graph_facts: list[str] = []
    relations: list[tuple[str, str, str]] = []

    for item in triples or []:
        head = rel = tail = ""
        if isinstance(item, (tuple, list)) and len(item) >= 3:
            head, rel, tail = _clean_label(item[0]), _clean_label(item[1]), _clean_label(item[2])
        elif isinstance(item, dict):
            head = _clean_label(
                item.get("head") or item.get("source") or item.get("subject") or item.get("from")
            )
            rel = _clean_label(
                item.get("relation") or item.get("type") or item.get("predicate") or item.get("label") or "RELATED_TO"
            )
            tail = _clean_label(
                item.get("tail") or item.get("target") or item.get("object") or item.get("to")
            )
        if not head or not tail:
            continue
        rel = rel or "RELATED_TO"
        nodes_by_id.setdefault(head, {"id": head, "type": "Entity"})
        nodes_by_id.setdefault(tail, {"id": tail, "type": "Entity"})
        edges.append({"source": head, "target": tail, "relation": rel})
        graph_facts.append(_format_cypher_fact(head, rel, tail))
        relations.append((head, rel, tail))

    return {
        "nodes": list(nodes_by_id.values()),
        "edges": edges,
        "entities": list(nodes_by_id.keys()),
        "relations": relations,
        "graph_facts": graph_facts,
    }


def from_neo4j_records(
    nodes: Iterable[Any],
    relationships: Iterable[Any],
) -> dict[str, Any]:
    """Convert Neo4j / LangChain `GraphDocument` nodes and relationships into a canonical subgraph dict.

    Supports both plain dicts and object instances with `.id`, `.type`, `.source`, `.target`, `.properties`.
    """
    nodes_by_id: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    graph_facts: list[str] = []
    relations: list[tuple[str, str, str]] = []

    def _first_val(d: dict[str, Any], *keys: str) -> Any:
        for k in keys:
            if k in d and d[k] is not None and str(d[k]).strip() != "":
                return d[k]
        return None

    def _node_id(n: Any) -> str:
        if isinstance(n, str):
            return n.strip()
        if isinstance(n, (int, float)) and not isinstance(n, bool):
            return _clean_label(n)
        if isinstance(n, dict):
            raw_props = n.get("properties")
            props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
            name_val = _first_val(n, "name", "id", "title")
            if name_val is None:
                name_val = _first_val(props, "name", "id")
            return _clean_label(name_val)
        attr_val = getattr(n, "id", None)
        if attr_val is None:
            attr_val = getattr(n, "name", None)
        return _clean_label(attr_val)

    def _node_type(n: Any) -> str:
        if isinstance(n, dict):
            labels = n.get("labels")
            if isinstance(labels, (list, tuple)) and labels:
                return _clean_label(labels[0])
            return _clean_label(n.get("type") or n.get("label") or "Entity")
        return _clean_label(getattr(n, "type", None) or "Entity")

    for n in nodes or []:
        nid = _node_id(n)
        if nid:
            nodes_by_id[nid] = {"id": nid, "type": _node_type(n)}

    for r in relationships or []:
        if isinstance(r, (tuple, list)):
            if len(r) >= 3:
                src_raw, rel_raw, tgt_raw = r[0], r[1], r[2]
                rel_type = _clean_label(rel_raw) or "RELATED_TO"
            elif len(r) == 2:
                src_raw, tgt_raw = r[0], r[1]
                rel_type = "RELATED_TO"
            else:
                continue
        elif isinstance(r, dict):
            src_raw = _first_val(r, "source", "from", "start", "start_node", "head")
            tgt_raw = _first_val(r, "target", "to", "end", "end_node", "tail")
            rel_type = (
                _clean_label(
                    _first_val(r, "type", "relation", "predicate", "label")
                )
                or "RELATED_TO"
            )
        else:
            src_raw = getattr(r, "source", None)
            if src_raw is None:
                src_raw = getattr(r, "start_node", None)
            tgt_raw = getattr(r, "target", None)
            if tgt_raw is None:
                tgt_raw = getattr(r, "end_node", None)
            rel_type = _clean_label(getattr(r, "type", None)) or "RELATED_TO"

        src = _node_id(src_raw) if not isinstance(src_raw, str) else src_raw.strip()
        tgt = _node_id(tgt_raw) if not isinstance(tgt_raw, str) else tgt_raw.strip()
        if not src or not tgt:
            continue

        nodes_by_id.setdefault(src, {"id": src, "type": "Entity"})
        nodes_by_id.setdefault(tgt, {"id": tgt, "type": "Entity"})
        edges.append({"source": src, "target": tgt, "relation": rel_type})
        graph_facts.append(_format_cypher_fact(src, rel_type, tgt))
        relations.append((src, rel_type, tgt))

    return {
        "nodes": list(nodes_by_id.values()),
        "edges": edges,
        "entities": list(nodes_by_id.keys()),
        "relations": relations,
        "graph_facts": graph_facts,
    }


def from_ms_graphrag_tables(
    entities_rows: Iterable[dict[str, Any]],
    relationships_rows: Iterable[dict[str, Any]],
    community_rows: Optional[Iterable[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Convert Microsoft GraphRAG Parquet/DataFrame records (`create_final_entities`,
    `create_final_relationships`, and optional `create_final_community_reports`) into
    KalibRAG's canonical subgraph and metadata format.
    """
    nodes_by_id: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    graph_facts: list[str] = []
    relations: list[tuple[str, str, str]] = []

    for row in entities_rows or []:
        if not isinstance(row, dict):
            continue
        title = _clean_label(row.get("title") or row.get("name") or row.get("id"))
        if not title:
            continue
        etype = _clean_label(row.get("type") or "Entity")
        desc = _clean_label(row.get("description") or "")
        nodes_by_id[title] = {"id": title, "type": etype, "description": desc}

    for row in relationships_rows or []:
        if not isinstance(row, dict):
            continue
        src = _clean_label(row.get("source") or row.get("head"))
        tgt = _clean_label(row.get("target") or row.get("tail"))
        if not src or not tgt:
            continue
        rel = _clean_label(row.get("relation") or row.get("type") or row.get("description") or "RELATED_TO")
        # In MS GraphRAG, `description` can be a full sentence; keep a concise relation label for Cypher fact
        rel_short = rel if len(rel) <= 40 and " " not in rel else "RELATED_TO"
        nodes_by_id.setdefault(src, {"id": src, "type": "Entity"})
        nodes_by_id.setdefault(tgt, {"id": tgt, "type": "Entity"})
        edges.append(
            {
                "source": src,
                "target": tgt,
                "relation": rel_short,
                "description": _clean_label(row.get("description") or ""),
                "weight": row.get("weight", 1.0),
            }
        )
        fact = _format_cypher_fact(src, rel_short, tgt)
        desc = _clean_label(row.get("description") or "")
        if desc and desc != rel_short:
            fact = f"{fact} ({desc})"
        graph_facts.append(fact)
        relations.append((src, rel_short, tgt))

    communities: list[str] = []
    community_summaries: list[str] = []
    for crow in community_rows or []:
        if not isinstance(crow, dict):
            continue
        ctitle = _clean_label(crow.get("title") or crow.get("community") or crow.get("id"))
        csummary = _clean_label(crow.get("summary") or crow.get("full_content"))
        if ctitle:
            communities.append(ctitle)
        if csummary:
            community_summaries.append(csummary)

    result: dict[str, Any] = {
        "nodes": list(nodes_by_id.values()),
        "edges": edges,
        "entities": list(nodes_by_id.keys()),
        "relations": relations,
        "graph_facts": graph_facts,
    }
    if communities:
        result["communities"] = communities
    if community_summaries:
        result["community_summary"] = "\n\n".join(community_summaries)
    return result


def normalize_subgraph_object(obj: Any) -> Optional[dict[str, Any]]:
    """Coerce a subgraph dict (`{"nodes": ..., "edges": ...}`), Neo4j dict (`{"nodes": ..., "relationships": ...}`),
    MS GraphRAG dict (`{"entities_rows": ..., "relationships_rows": ...}`), or triple list into canonical form.
    """
    if obj is None:
        return None
    if isinstance(obj, (list, tuple)):
        return from_triples(obj)
    if isinstance(obj, dict):
        if "entities_rows" in obj or "relationships_rows" in obj:
            return from_ms_graphrag_tables(
                obj.get("entities_rows", []),
                obj.get("relationships_rows", []),
                obj.get("community_rows"),
            )
        if "relationships" in obj and "edges" not in obj:
            return from_neo4j_records(obj.get("nodes", []), obj.get("relationships", []))
        if "triples" in obj and "nodes" not in obj:
            return from_triples(obj.get("triples", []))
        if "nodes" in obj or "edges" in obj:
            return from_neo4j_records(obj.get("nodes", []), obj.get("edges", []))
    return None


def normalize_subgraph_metadata(metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Enrich `metadata` in-place (on a shallow copy) when `retrieved_subgraph`, `expected_subgraph`,
    or `retrieved_triples` / `gold_triples` are present, populating `graph_facts_retrieved`,
    `extracted_entities`, `extracted_relations`, `gold_entities`, and `gold_relations`.
    """
    meta = dict(metadata or {})

    ret_sub = normalize_subgraph_object(
        meta.get("retrieved_subgraph") or meta.get("retrieved_triples")
    )
    if ret_sub is not None:
        if "graph_facts_retrieved" not in meta and ret_sub.get("graph_facts"):
            meta["graph_facts_retrieved"] = ret_sub["graph_facts"]
        if "extracted_entities" not in meta and ret_sub.get("entities"):
            meta["extracted_entities"] = ret_sub["entities"]
        if "extracted_relations" not in meta and ret_sub.get("relations"):
            meta["extracted_relations"] = ret_sub["relations"]
        if "communities" not in meta and ret_sub.get("communities"):
            meta["communities"] = ret_sub["communities"]
        if "community_summary" not in meta and ret_sub.get("community_summary"):
            meta["community_summary"] = ret_sub["community_summary"]

    exp_sub = normalize_subgraph_object(
        meta.get("expected_subgraph") or meta.get("gold_subgraph") or meta.get("gold_triples")
    )
    if exp_sub is not None:
        if "gold_entities" not in meta and exp_sub.get("entities"):
            meta["gold_entities"] = exp_sub["entities"]
        if "gold_relations" not in meta and exp_sub.get("relations"):
            meta["gold_relations"] = exp_sub["relations"]

    return meta
