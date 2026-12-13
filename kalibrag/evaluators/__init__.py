"""Evaluator subpackage providing RAG, GraphRAG, retrieval, text-similarity, and generic scorers.

Purpose:
    Groups track-specific metric evaluators implementing ``BaseEvaluator``.
Inputs / Outputs:
    Scores system outputs against contexts, references, and metadata into metric dictionaries.
Architecture Fit:
    Evaluators are resolved by name or dotted path via ``kalibrag.core.registry``.
"""
