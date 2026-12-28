"""In-process Python callable System-Under-Test (SUT) adapter for KalibRAG.

Purpose:
    Wraps any Python function or `module.path:function_name` import string so users can
    evaluate in-process RAG/GraphRAG pipelines directly without spinning up an HTTP server
    or writing a custom `BaseAdapter` subclass.
Inputs:
    - fn: Either a Python callable `(example_input, metadata) -> str | dict | AdapterResponse`
          (or single-argument `(example_input) -> ...`) or an import string `"pkg.mod:fn"`.
Outputs:
    - `AdapterResponse` containing `output`, `context`, `latency_ms`, and `metadata`.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib
import inspect
import time
from typing import Any, Callable, Optional, Union

from kalibrag.contracts.adapter import AdapterResponse, BaseAdapter
from kalibrag.core.context import normalize_context


def _resolve_callable(target: Union[str, Callable[..., Any]]) -> Callable[..., Any]:
    if callable(target):
        return target
    if isinstance(target, str) and ":" in target:
        mod_path, attr_name = target.split(":", 1)
        module = importlib.import_module(mod_path.strip())
        fn = getattr(module, attr_name.strip())
        if not callable(fn):
            raise TypeError(f"Resolved attribute '{target}' is not callable.")
        return fn
    raise ValueError(
        "PythonCallableAdapter requires a callable `fn` or an import path `'module.submodule:func_name'`."
    )


def _is_async_callable(fn: Callable[..., Any]) -> bool:
    if inspect.iscoroutinefunction(fn):
        return True
    call_attr = getattr(fn, "__call__", None)
    return call_attr is not None and inspect.iscoroutinefunction(call_attr)


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


class PythonCallableAdapter(BaseAdapter):
    """Adapter that invokes a local Python function (sync or async) for each example."""

    def __init__(
        self,
        fn: Union[str, Callable[..., Any]],
        pass_metadata: Optional[bool] = None,
    ) -> None:
        self.fn = _resolve_callable(fn)
        if pass_metadata is None:
            try:
                sig = inspect.signature(self.fn)
                pos_params = [
                    p
                    for p in sig.parameters.values()
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                ]
                if len(pos_params) >= 2:
                    second = pos_params[1]
                    self.pass_metadata = (
                        second.default is inspect.Parameter.empty
                        or second.name.lower() in {"metadata", "meta", "example_metadata"}
                    )
                else:
                    self.pass_metadata = False
            except (ValueError, TypeError):
                self.pass_metadata = False
        else:
            self.pass_metadata = bool(pass_metadata)

    @staticmethod
    def _coerce_result(raw: Any, latency_ms: float) -> AdapterResponse:
        if isinstance(raw, AdapterResponse):
            if raw.latency_ms is None:
                raw.latency_ms = latency_ms
            return raw
        if isinstance(raw, dict):
            out_val: Any = ""
            for key in ("output", "answer", "response"):
                if key in raw and raw[key] is not None:
                    out_val = raw[key]
                    break
            out = str(out_val)

            ctx_aliases = (
                "context",
                "contexts",
                "retrieved_context",
                "retrieved_contexts",
                "documents",
                "docs",
                "passages",
                "chunks",
            )
            ctx_raw: Any = None
            for key in ctx_aliases:
                if key in raw and raw[key] is not None:
                    ctx_raw = raw[key]
                    break
            ctx, context_meta = normalize_context(ctx_raw)
            excluded = {"output", "answer", "response", "metadata", *ctx_aliases}
            meta = dict(raw.get("metadata") or {})
            for k, v in raw.items():
                if k not in excluded:
                    meta[k] = v
            if any(context_meta):
                meta["context_metadata"] = context_meta
            return AdapterResponse(output=out, context=ctx, latency_ms=latency_ms, metadata=meta)
        if isinstance(raw, tuple) and len(raw) in (2, 3):
            out = "" if raw[0] is None else str(raw[0])
            ctx, context_meta = normalize_context(raw[1])
            meta: dict[str, Any] = {}
            if len(raw) == 3:
                if raw[2] is not None and not isinstance(raw[2], dict):
                    return AdapterResponse(output=str(raw), context=None, latency_ms=latency_ms, metadata={})
                if isinstance(raw[2], dict):
                    meta = dict(raw[2])
            if any(context_meta):
                meta["context_metadata"] = context_meta
            return AdapterResponse(output=out, context=ctx, latency_ms=latency_ms, metadata=meta)
        return AdapterResponse(output=str(raw), context=None, latency_ms=latency_ms, metadata={})

    def run(self, example_input: str, metadata: Optional[dict[str, Any]] = None) -> AdapterResponse:
        started = time.monotonic()
        raw = self.fn(example_input, metadata) if self.pass_metadata else self.fn(example_input)
        if inspect.isawaitable(raw):
            raw = _run_coro_sync(raw)
        latency_ms = (time.monotonic() - started) * 1000.0
        return self._coerce_result(raw, latency_ms=latency_ms)

    async def arun(self, example_input: str, metadata: Optional[dict[str, Any]] = None) -> AdapterResponse:
        started = time.monotonic()
        if _is_async_callable(self.fn):
            raw = await (
                self.fn(example_input, metadata) if self.pass_metadata else self.fn(example_input)
            )
        else:
            raw = await (
                asyncio.to_thread(self.fn, example_input, metadata)
                if self.pass_metadata
                else asyncio.to_thread(self.fn, example_input)
            )
            if inspect.isawaitable(raw):
                raw = await raw
        latency_ms = (time.monotonic() - started) * 1000.0
        return self._coerce_result(raw, latency_ms=latency_ms)
