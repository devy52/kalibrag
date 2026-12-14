"""Real integration reliability tests: live HTTP server, auth, timeouts, malformed payloads,
large contexts, async concurrency/cancellation, and real framework documents.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time
from typing import Any, Iterator
import urllib.error

import pytest

from kalibrag.adapters.http import HttpAdapter
from kalibrag.adapters.python_callable import PythonCallableAdapter
from kalibrag.api import evaluate
from kalibrag.core.config import EvalConfig
from kalibrag.core.dataset import EvalExample
from kalibrag.core.runner import Runner


@contextmanager
def _local_rag_server() -> Iterator[str]:
    """Start an ephemeral local ThreadingHTTPServer simulating real RAG endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def _send_bytes(self, status: int, body: bytes, content_type: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            body = self._read_json_body()
            if self.path == "/auth-rag":
                if self.headers.get("Authorization") != "Bearer secret-token":
                    self._send_bytes(401, json.dumps({"error": "unauthorized"}).encode("utf-8"))
                    return
                payload = {
                    "answer": f"Authorized answer for: {body.get('query', '')}",
                    "context": [
                        {
                            "page_content": "Authorized passage.",
                            "metadata": {"source": "secure.pdf"},
                        }
                    ],
                }
                self._send_bytes(200, json.dumps(payload).encode("utf-8"))
            elif self.path == "/slow":
                time.sleep(0.45)
                try:
                    self._send_bytes(200, json.dumps({"answer": "late"}).encode("utf-8"))
                except OSError:
                    pass
            elif self.path == "/malformed-json":
                self._send_bytes(200, b"{truncated_json: [1, 2")
            elif self.path == "/html-error":
                self._send_bytes(200, b"<html><body>502 Bad Gateway</body></html>", "text/html")
            elif self.path == "/non-dict":
                self._send_bytes(200, json.dumps(["list", "payload"]).encode("utf-8"))
            elif self.path == "/non-utf8":
                self._send_bytes(200, b"\xff\xfeplain fallback")
            elif self.path == "/large-context":
                docs = [
                    {
                        "page_content": f"Chunk {i}: " + ("Enterprise GraphRAG context data. " * 65),
                        "metadata": {"source": f"doc_{i}.pdf", "chunk_idx": i},
                    }
                    for i in range(60)
                ]
                self._send_bytes(
                    200,
                    json.dumps({"answer": "Enterprise GraphRAG answer.", "context": docs}).encode("utf-8"),
                )
            else:
                self._send_bytes(404, b'{"error":"not found"}')

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_http_adapter_auth_timeouts_malformed_and_large_contexts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    with _local_rag_server() as base_url:
        # 1. Authentication success & 401 failure (plus Runner error isolation)
        authed = HttpAdapter(
            url=f"{base_url}/auth-rag",
            headers={"Authorization": "Bearer secret-token"},
        )
        ok_res = authed.run("What is the policy?")
        assert ok_res.output == "Authorized answer for: What is the policy?"
        assert ok_res.context == ["Authorized passage."]
        assert ok_res.metadata == {"context_metadata": [{"source": "secure.pdf"}]}

        unauthed = HttpAdapter(url=f"{base_url}/auth-rag")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            unauthed.run("What is the policy?")
        assert exc_info.value.code == 401
        exc_info.value.close()

        err_eval = evaluate(
            data=[{"input": "Q"}],
            track="text_similarity",
            metrics=["exact_match"],
            adapter="http",
            adapter_config={"url": f"{base_url}/auth-rag"},
            on_error="record",
            no_cache=True,
        )
        assert err_eval.error_count == 1
        assert "HTTPError" in err_eval.per_example[0]["error"]

        # 2. Timeout enforcement against slow live HTTP endpoint
        slow_adapter = HttpAdapter(url=f"{base_url}/slow", timeout=0.12)
        with pytest.raises((TimeoutError, socket.timeout, urllib.error.URLError)):
            slow_adapter.run("ping")

        # 3. Malformed / unexpected HTTP response bodies degrade safely without crashing
        malformed_res = HttpAdapter(url=f"{base_url}/malformed-json").run("q")
        assert malformed_res.output == "{truncated_json: [1, 2"
        assert malformed_res.context is None

        html_res = HttpAdapter(url=f"{base_url}/html-error").run("q")
        assert "502 Bad Gateway" in html_res.output
        assert html_res.context is None

        non_dict_res = HttpAdapter(url=f"{base_url}/non-dict").run("q")
        assert non_dict_res.output == "['list', 'payload']"
        assert non_dict_res.context is None

        non_utf8_res = HttpAdapter(url=f"{base_url}/non-utf8").run("q")
        assert "plain fallback" in non_utf8_res.output
        assert non_utf8_res.context is None

        # 4. Large retrieved context (>120 KB across 60 structured documents) evaluated end-to-end
        large_adapter = HttpAdapter(url=f"{base_url}/large-context", timeout=5.0)
        large_res = large_adapter.run("Summarize")
        assert large_res.context is not None
        assert len(large_res.context) == 60
        assert sum(len(c) for c in large_res.context) > 120_000
        assert large_res.context[0].startswith("Chunk 0:")
        assert large_res.metadata is not None
        assert len(large_res.metadata["context_metadata"]) == 60
        assert large_res.metadata["context_metadata"][59] == {
            "source": "doc_59.pdf",
            "chunk_idx": 59,
        }

        large_eval = evaluate(
            data=[{"input": "Summarize"}],
            track="rag",
            metrics=["faithfulness"],
            adapter="http",
            adapter_config={"url": f"{base_url}/large-context", "timeout": 5.0},
            judge_backend="dummy",
            no_cache=True,
        )
        assert large_eval.error_count == 0
        assert "faithfulness" in large_eval.scores


def test_async_concurrency_and_cancellation() -> None:
    async def _slow_pipeline(query: str) -> dict[str, Any]:
        await asyncio.sleep(0.15)
        return {"answer": f"Async answer: {query}", "context": [f"ctx for {query}"]}

    async def _exercise() -> None:
        rows = [{"input": f"Q{i}", "reference": f"Async answer: Q{i}"} for i in range(4)]
        cfg = EvalConfig(
            track="text_similarity",
            dataset=rows,
            adapter="callable",
            adapter_config={"fn": _slow_pipeline},
            metrics=["exact_match"],
            max_concurrency=4,
            cache=False,
            save_run=False,
        )
        started = time.monotonic()
        res = await Runner(cfg).arun()
        elapsed = time.monotonic() - started
        assert len(res.per_example) == 4
        assert res.error_count == 0
        assert res.aggregate()["exact_match"] == 1.0
        # 4 concurrent 0.15s coroutines must finish well below sequential 0.60s
        assert elapsed < 0.45

        # Cancellation propagation mid-flight
        async def _cancellable_pipeline(query: str) -> dict[str, Any]:
            await asyncio.sleep(5.0)
            return {"answer": query}

        cancel_cfg = EvalConfig(
            track="text_similarity",
            dataset=[{"input": "Q1", "reference": "Q1"}],
            adapter="callable",
            adapter_config={"fn": _cancellable_pipeline},
            metrics=["exact_match"],
            cache=False,
            save_run=False,
        )
        task = asyncio.create_task(Runner(cancel_cfg).arun())
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_exercise())


def test_real_langchain_document_integration_when_available() -> None:
    try:
        from langchain_core.documents import Document as LCDocument  # type: ignore[import-not-found]
    except ImportError:
        @dataclass
        class LCDocument:  # fallback stub only in minimal envs lacking langchain-core
            page_content: str
            metadata: dict[str, Any]

    docs = [
        LCDocument(page_content="Refunds take 30 days.", metadata={"source": "policy.md", "page": 1}),
        LCDocument(page_content="Receipts are required.", metadata={"source": "policy.md", "page": 2}),
    ]

    def lc_pipeline(query: str) -> dict[str, Any]:
        return {"answer": "Refunds take 30 days with a receipt.", "context": docs}

    adapter_res = PythonCallableAdapter(lc_pipeline).run("Refund policy?")
    assert adapter_res.context == ["Refunds take 30 days.", "Receipts are required."]
    assert adapter_res.metadata == {
        "context_metadata": [
            {"source": "policy.md", "page": 1},
            {"source": "policy.md", "page": 2},
        ]
    }

    ex = EvalExample.model_validate(
        {"input": "Refund policy?", "context": docs, "output": "Refunds take 30 days."}
    )
    assert ex.context == ["Refunds take 30 days.", "Receipts are required."]
    assert ex.metadata["context_metadata"] == [
        {"source": "policy.md", "page": 1},
        {"source": "policy.md", "page": 2},
    ]

    res = evaluate(
        data=[ex],
        track="rag",
        metrics=["faithfulness"],
        judge_backend="dummy",
        adapter="static",
        no_cache=True,
    )
    assert res.error_count == 0
    assert res.per_example[0]["context"] == ["Refunds take 30 days.", "Receipts are required."]
