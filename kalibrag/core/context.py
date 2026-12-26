"""Shared retrieved-context normalization across adapters, datasets, and telemetry.

Purpose:
    Extracts plain passage text and per-document source metadata from heterogeneous
    RAG/GraphRAG payloads (strings, LangChain/LlamaIndex/Haystack dicts or Document
    objects, nested ``NodeWithScore`` structures, and single-document payloads).
Inputs / Outputs:
    Accepts any raw context value; returns ``(context_texts, context_metadata)`` where
    ``context_texts`` is ``Optional[list[str]]`` and ``context_metadata`` aligns 1:1
    with each normalized text entry.
Architecture Fit:
    Core normalization helper shared by ``HttpAdapter``, ``PythonCallableAdapter``,
    ``EvalExample``, and ``telemetry.format_openinference_span``.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Sequence

_TEXT_FIELDS: tuple[str, ...] = (
    "page_content",
    "text",
    "content",
    "passage",
    "chunk",
    "paragraph_text",
    "excerpt",
    "snippet",
)
_METADATA_DICT_FIELDS: tuple[str, ...] = ("metadata", "meta")
_OBJECT_META_ATTRS: tuple[str, ...] = ("score", "id", "id_", "doc_id", "source")
_PRIMITIVE_TYPES = (str, bytes, bytearray, int, float, bool)


def _is_duck_document(obj: Any, extra_text_fields: Sequence[str] = ()) -> bool:
    """Return True if *obj* is a non-primitive object exposing document text or node hooks."""
    if obj is None or isinstance(obj, _PRIMITIVE_TYPES) or isinstance(obj, (dict, list, tuple, set)):
        return False
    if hasattr(obj, "node"):
        return True
    for field in (*extra_text_fields, *_TEXT_FIELDS):
        if hasattr(obj, field) and not callable(getattr(obj, field, None)):
            return True
    get_content = getattr(obj, "get_content", None)
    return callable(get_content)


def _extract_dict_meta(mapping: dict[str, Any], excluded_keys: set[str]) -> dict[str, Any]:
    """Collect nested ``metadata``/``meta`` dicts plus remaining non-text keys."""
    merged: dict[str, Any] = {}
    for meta_key in _METADATA_DICT_FIELDS:
        nested = mapping.get(meta_key)
        if isinstance(nested, dict):
            merged.update(nested)
    for k, v in mapping.items():
        if k not in excluded_keys and k not in _METADATA_DICT_FIELDS and k != "node":
            merged[k] = v
    return merged


def _extract_object_meta(obj: Any) -> dict[str, Any]:
    """Collect dict ``.metadata``/``.meta`` plus common scalar document attributes."""
    merged: dict[str, Any] = {}
    for meta_key in _METADATA_DICT_FIELDS:
        nested = getattr(obj, meta_key, None)
        if isinstance(nested, dict):
            merged.update(nested)
    for attr in _OBJECT_META_ATTRS:
        val = getattr(obj, attr, None)
        if val is not None and not callable(val):
            merged.setdefault(attr, val)
    return merged


def _normalize_single_item(
    item: Any,
    extra_text_fields: Sequence[str] = (),
) -> Optional[tuple[str, dict[str, Any]]]:
    """Normalize one context entry into ``(text, metadata_dict)`` or ``None`` if null."""
    if item is None:
        return None
    if isinstance(item, str):
        return item, {}

    text_fields = tuple(f for f in (*extra_text_fields, *_TEXT_FIELDS) if f)

    if isinstance(item, dict):
        # Unwrap LlamaIndex NodeWithScore-style ``{"node": ..., "score": ...}`` payloads
        # while preserving outer attributes (e.g. score) in metadata.
        if "node" in item and item["node"] is not None:
            outer_meta = _extract_dict_meta(item, excluded_keys=set())
            inner_res = _normalize_single_item(item["node"], extra_text_fields=extra_text_fields)
            if inner_res is not None:
                inner_text, inner_meta = inner_res
                merged_meta = dict(inner_meta)
                for k, v in outer_meta.items():
                    merged_meta.setdefault(k, v)
                return inner_text, merged_meta

        for field in text_fields:
            if field in item and item[field] is not None:
                text_val = str(item[field])
                meta = _extract_dict_meta(item, excluded_keys={field})
                return text_val, meta

        return json.dumps(item, sort_keys=True, default=str), {}

    if not isinstance(item, _PRIMITIVE_TYPES):
        # Unwrap duck-typed NodeWithScore objects exposing ``.node``.
        inner_node = getattr(item, "node", None)
        if inner_node is not None and inner_node is not item:
            inner_res = _normalize_single_item(inner_node, extra_text_fields=extra_text_fields)
            if inner_res is not None:
                inner_text, inner_meta = inner_res
                outer_meta = _extract_object_meta(item)
                merged_meta = dict(inner_meta)
                for k, v in outer_meta.items():
                    merged_meta.setdefault(k, v)
                return inner_text, merged_meta

        for field in text_fields:
            val = getattr(item, field, None)
            if val is not None and not callable(val):
                return str(val), _extract_object_meta(item)

        get_content = getattr(item, "get_content", None)
        if callable(get_content):
            content_val = get_content()
            if content_val is not None:
                return str(content_val), _extract_object_meta(item)

    return str(item), {}


def normalize_context(
    raw_context: Any,
    extra_text_fields: Sequence[str] = (),
) -> tuple[Optional[list[str]], list[dict[str, Any]]]:
    """Normalize heterogeneous context values into ``(list[str] | None, list[dict])``.

    Preserves ``None`` as ``(None, [])`` and an explicit empty list/tuple as ``([], [])``.
    """
    if raw_context is None:
        return None, []
    if isinstance(raw_context, str):
        return [raw_context], [{}]

    items: list[Any]
    if isinstance(raw_context, (list, tuple)):
        if len(raw_context) == 0:
            return [], []
        items = list(raw_context)
    elif hasattr(raw_context, "tolist") and callable(getattr(raw_context, "tolist")):
        converted = raw_context.tolist()
        if isinstance(converted, list):
            if len(converted) == 0:
                return [], []
            items = converted
        else:
            items = [converted]
    elif isinstance(raw_context, dict) or _is_duck_document(raw_context, extra_text_fields=extra_text_fields):
        items = [raw_context]
    elif isinstance(raw_context, Sequence) and not isinstance(raw_context, (bytes, bytearray)):
        if len(raw_context) == 0:
            return [], []
        items = list(raw_context)
    elif not isinstance(raw_context, (bytes, bytearray, int, float, bool)):
        try:
            items = list(raw_context)
        except TypeError:
            return None, []
        if len(items) == 0:
            return [], []
    else:
        return None, []

    texts: list[str] = []
    metas: list[dict[str, Any]] = []
    for item in items:
        normalized = _normalize_single_item(item, extra_text_fields=extra_text_fields)
        if normalized is None:
            continue
        text, meta = normalized
        texts.append(text)
        metas.append(meta)
    return texts, metas
