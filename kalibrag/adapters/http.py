"""HTTP endpoint System-Under-Test (SUT) adapter for KalibRAG.

Purpose:
    Calls a live REST / FastAPI RAG or GraphRAG endpoint over HTTP(S) using standard-library
    `urllib.request` (sync) and `asyncio.to_thread` (async), mapping JSON response fields
    into KalibRAG's canonical `AdapterResponse(output, context, latency_ms, metadata)`.
Inputs:
    - url: Target HTTP(S) endpoint URL (required).
    - method: HTTP method (default: `"POST"`).
    - headers: Optional dict of HTTP request headers.
    - timeout: Request timeout in seconds (default: `60.0`).
    - input_key: JSON request key for the question/query string (default: `"query"`).
    - output_key: JSON response key for the generated answer string (default: `"answer"`).
    - context_key: JSON response key for retrieved context chunks (default: `"context"`).
Outputs:
    - `AdapterResponse` containing `output`, `context`, `latency_ms`, and `metadata`.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from typing import Any, Optional, Union

from kalibrag.contracts.adapter import AdapterResponse, BaseAdapter
from kalibrag.core.context import normalize_context


def _normalize_key_arg(value: Union[str, Sequence[str]], param_name: str) -> tuple[str, ...]:
    """Normalize a single key or non-empty sequence of keys into a stripped tuple."""
    if isinstance(value, str):
        cleaned = (value.strip(),) if value.strip() else ()
    elif isinstance(value, Sequence):
        cleaned = tuple(str(k).strip() for k in value if str(k).strip())
    else:
        cleaned = ()
    if not cleaned:
        raise ValueError(f"HttpAdapter requires a non-empty `{param_name}` string or sequence of keys.")
    return cleaned


class HttpAdapter(BaseAdapter):
    """Adapter that queries a live HTTP/REST RAG or GraphRAG service."""

    def __init__(
        self,
        url: str,
        method: str = "POST",
        headers: Optional[dict[str, str]] = None,
        timeout: float = 60.0,
        input_key: str = "query",
        output_key: Union[str, Sequence[str]] = "answer",
        context_key: Union[str, Sequence[str]] = "context",
        include_metadata: bool = False,
        extra_payload: Optional[dict[str, Any]] = None,
        context_text_key: Optional[str] = None,
        trust_env: bool = True,
    ) -> None:
        if not url or not str(url).strip():
            raise ValueError("HttpAdapter requires a non-empty `url`.")
        cleaned_url = str(url).strip()
        scheme = urllib.parse.urlparse(cleaned_url).scheme.lower()
        if scheme not in ("http", "https"):
            raise ValueError(f"HttpAdapter requires an http:// or https:// URL; got scheme {scheme!r}.")
        cleaned_output_keys = _normalize_key_arg(output_key, "output_key")
        cleaned_context_keys = _normalize_key_arg(context_key, "context_key")
        if isinstance(timeout, bool):
            raise ValueError(f"HttpAdapter timeout must be a positive finite number; got bool {timeout!r}.")
        try:
            timeout_val = float(timeout)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"HttpAdapter timeout must be a positive finite number; got {timeout!r}.") from exc
        if not math.isfinite(timeout_val) or timeout_val <= 0:
            raise ValueError(f"HttpAdapter timeout must be a positive finite number; got {timeout!r}.")
        self.url = cleaned_url
        self.method = method.upper().strip()
        self._explicit_headers = dict(headers or {})
        default_headers = {} if self.method in ("GET", "HEAD") else {"Content-Type": "application/json"}
        self.headers = {**default_headers, **self._explicit_headers}
        self.timeout = timeout_val
        self.input_key = input_key
        self.output_keys: tuple[str, ...] = cleaned_output_keys
        self.output_key: str = self.output_keys[0]
        self.context_keys: tuple[str, ...] = cleaned_context_keys
        self.context_key: str = self.context_keys[0]
        self._multi_context_keys: bool = not isinstance(context_key, str) and len(self.context_keys) > 1
        self.include_metadata = include_metadata
        self.extra_payload = dict(extra_payload or {})
        cleaned_context_text_key = context_text_key.strip() if isinstance(context_text_key, str) else None
        self.context_text_key: Optional[str] = cleaned_context_text_key or None
        self.trust_env = bool(trust_env)

    def _build_payload(self, example_input: str, metadata: Optional[dict[str, Any]]) -> bytes:
        body: dict[str, Any] = {**self.extra_payload, self.input_key: example_input}
        if self.include_metadata and metadata:
            body["metadata"] = metadata
        return json.dumps(body).encode("utf-8")

    def _parse_response(self, raw_bytes: bytes, latency_ms: float) -> AdapterResponse:
        text = raw_bytes.decode("utf-8", errors="replace").strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return AdapterResponse(output=text, context=None, latency_ms=latency_ms, metadata={})

        if not isinstance(data, dict):
            return AdapterResponse(output=str(data), context=None, latency_ms=latency_ms, metadata={})

        output_val: Any = ""
        for key in (*self.output_keys, "output", "answer", "response"):
            if key in data and data[key] is not None:
                output_val = data[key]
                break

        ctx_aliases = (
            self.context_key,
            "contexts",
            "retrieved_context",
            "retrieved_contexts",
            "documents",
            "docs",
            "passages",
            "chunks",
        )
        extra_fields = (self.context_text_key,) if self.context_text_key else ()
        if self._multi_context_keys:
            merged_texts: list[str] = []
            merged_meta: list[dict[str, Any]] = []
            saw_any = False
            for key in self.context_keys:
                if key in data and data[key] is not None:
                    part_texts, part_meta = normalize_context(
                        data[key], extra_text_fields=extra_fields
                    )
                    if part_texts is not None:
                        saw_any = True
                        merged_texts.extend(part_texts)
                        merged_meta.extend(part_meta)
            context_list = merged_texts if saw_any else None
            context_meta = merged_meta
        else:
            ctx_val: Any = None
            for key in ctx_aliases:
                if key in data and data[key] is not None:
                    ctx_val = data[key]
                    break
            context_list, context_meta = normalize_context(ctx_val, extra_text_fields=extra_fields)

        reserved = {
            *self.output_keys,
            "output",
            "answer",
            "response",
            *self.context_keys,
            *ctx_aliases,
        }
        resp_meta: dict[str, Any] = {k: v for k, v in data.items() if k not in reserved}
        if isinstance(data.get("metadata"), dict):
            resp_meta.update(data["metadata"])
        if any(context_meta):
            resp_meta["context_metadata"] = context_meta

        return AdapterResponse(
            output=str(output_val),
            context=context_list,
            latency_ms=latency_ms,
            metadata=resp_meta,
        )

    def run(self, example_input: str, metadata: Optional[dict[str, Any]] = None) -> AdapterResponse:
        if urllib.parse.urlparse(self.url).scheme.lower() not in ("http", "https"):
            raise ValueError(f"HttpAdapter only permits http:// or https:// URLs; got {self.url!r}.")
        if self.method in ("GET", "HEAD"):
            parsed = urllib.parse.urlparse(self.url)
            existing = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
            params: dict[str, Any] = {**self.extra_payload, self.input_key: example_input}
            merged_query = urllib.parse.urlencode([*existing, *[(k, str(v)) for k, v in params.items()]])
            target_url = urllib.parse.urlunparse(parsed._replace(query=merged_query))
            payload = None
        else:
            target_url = self.url
            payload = self._build_payload(example_input, metadata)
        req = urllib.request.Request(
            target_url,
            data=payload,
            headers=self.headers,
            method=self.method,
        )
        started = time.monotonic()
        # http/https scheme enforced above and in __init__
        if self.trust_env:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # nosec B310
                raw_bytes = resp.read()
        else:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout) as resp:  # nosec B310
                raw_bytes = resp.read()
        latency_ms = (time.monotonic() - started) * 1000.0
        return self._parse_response(raw_bytes, latency_ms=latency_ms)

    async def arun(self, example_input: str, metadata: Optional[dict[str, Any]] = None) -> AdapterResponse:
        return await asyncio.to_thread(self.run, example_input, metadata)
