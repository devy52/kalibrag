"""Thinking-model-safe baseline harnesses for cross-framework comparison.

Purpose:
    Provides hardened evaluation adapters and error classifiers for external baselines
    and holistic zero-shot prompting so reasoning models emitting ``<think>...</think>``
    blocks or truncated JSON arrays are handled consistently in ``kalibrag.compare()``.
Inputs:
    Question, candidate answer, normalized retrieved passages, and OpenAI-compatible or
    LiteLLM judge credentials/endpoint settings.
Outputs:
    Structured per-item result dictionaries (``faithfulness``, ``claim_count``,
    ``llm_call_count``, ``adapter_version``, ``error``) and normalized failure categories.
Architecture Fit:
    Isolated under ``kalibrag.evaluators``; third-party frameworks (``deepeval``,
    ``ragchecker``) are imported lazily only when requested by the caller.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import threading
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Type, cast

from kalibrag.core.stats import classify_baseline_error as classify_baseline_error

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

if TYPE_CHECKING:
    FaithfulnessMetric: Any
    LLMTestCase: Any
    _DEEPEVAL_AVAILABLE: bool

    class DeepEvalBaseLLM:
        def __init__(self, *args: Any, **kwargs: Any) -> None: ...
else:
    try:
        from deepeval.metrics import FaithfulnessMetric  # pyright: ignore[reportMissingImports]
        from deepeval.models import DeepEvalBaseLLM  # pyright: ignore[reportMissingImports]
        from deepeval.test_case import LLMTestCase  # pyright: ignore[reportMissingImports]

        _DEEPEVAL_AVAILABLE = True
    except ImportError:  # pragma: no cover - optional third-party baseline dependency
        FaithfulnessMetric = None
        LLMTestCase = None
        _DEEPEVAL_AVAILABLE = False

        class DeepEvalBaseLLM:
            """Fallback stub when optional `deepeval` package is not installed."""

            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass


THINKING_ADAPTER_DE_VERSION = "deepeval_thinking_safe_v1"
THINKING_ADAPTER_DE_V2_VERSION = "deepeval_thinking_safe_v2"
THINKING_ADAPTER_RC_VERSION = "ragchecker_official_pkg_v1"
THINKING_ADAPTER_ZS_VERSION = "zeroshot_faithfulness_thinking_safe_v1"

DEFAULT_MAX_TOKENS = 8192
DEEPEVAL_EXTENDED_MAX_TOKENS = 16384
DEFAULT_TIMEOUT_SEC = 180.0
DEFAULT_BATCH_WORKERS = 4

_TRUNCATED_ARRAY_HEAD_RE = re.compile(r'^\{\s*"(truths|claims|verdicts)"\s*:\s*\[')
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_RE = re.compile(r"<think>", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_-]+)?\s*(.*?)```", re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*([\{\[].*?[\}\]])\s*```", re.DOTALL | re.IGNORECASE)


def strip_thinking_and_fences(raw_text: str) -> str:
    """Remove ``<think>...</think>`` blocks and Markdown code fences, failing closed on truncation."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Assistant content was empty; cannot parse baseline output.")

    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    open_match = _OPEN_THINK_RE.search(cleaned)
    if open_match is not None:
        # Unclosed <think> signals max_tokens exhaustion inside reasoning; salvage only if
        # a complete fenced JSON block was emitted after the opening tag.
        tail = cleaned[open_match.end() :]
        fenced_json = _FENCED_JSON_RE.search(tail)
        if fenced_json is None:
            raise ValueError("Reasoning block truncated before closing </think> tag.")
        cleaned = fenced_json.group(1).strip()

    fence_match = _FENCED_BLOCK_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[0].lstrip().startswith("```"):
            body = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            cleaned = "\n".join(body).strip()

    if not cleaned:
        raise ValueError("Assistant content contained only thinking/fence wrappers with no payload.")
    return cleaned


def extract_json_object(cleaned_text: str) -> Dict[str, Any]:
    """Parse a JSON object from cleaned LLM text, tolerating brief wrapper prose."""
    try:
        parsed = json.loads(cleaned_text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned_text.find("{")
    end = cleaned_text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Expected JSON object in cleaned response; got {cleaned_text[:120]!r}")

    parsed = json.loads(cleaned_text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError(f"Parsed JSON root must be an object; got {type(parsed).__name__}")
    return parsed


def salvage_truncated_json_object(cleaned_text: str) -> Dict[str, Any]:
    """Recover completed elements from a truncated DeepEval JSON array payload.

    Supports truncated ``{"truths": [...]}``, ``{"claims": [...]}``, and
    ``{"verdicts": [...]}`` responses caused by output-budget cutoff. Fails closed
    with ``ValueError`` unless at least one complete element is recovered so an
    empty list never yields a vacuous ``1.0`` faithfulness score.
    """
    try:
        return extract_json_object(cleaned_text)
    except (ValueError, json.JSONDecodeError):
        pass

    start = cleaned_text.find("{")
    if start == -1:
        raise ValueError(f"Expected JSON object in cleaned response; got {cleaned_text[:120]!r}")

    tail = cleaned_text[start:]
    head_match = _TRUNCATED_ARRAY_HEAD_RE.match(tail)
    if head_match is None:
        raise ValueError(f"Truncated payload did not match DeepEval schema keys; got {tail[:120]!r}")

    key = head_match.group(1)
    pos = head_match.end()
    decoder = json.JSONDecoder()
    recovered: List[Any] = []
    n = len(tail)

    while pos < n:
        while pos < n and tail[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or tail[pos] == "]":
            break
        try:
            item, next_pos = decoder.raw_decode(tail, pos)
        except json.JSONDecodeError:
            break
        if key in ("truths", "claims"):
            if isinstance(item, str) and item.strip():
                recovered.append(item)
        elif key == "verdicts" and isinstance(item, dict):
            verdict_val = str(item.get("verdict", "")).strip().lower()
            if verdict_val in {"yes", "no", "idk"}:
                recovered.append({"verdict": verdict_val, "reason": str(item.get("reason", ""))})
        pos = next_pos

    if not recovered:
        raise ValueError(
            f"Truncated DeepEval `{key}` JSON yielded 0 complete elements; failing closed."
        )
    return {key: recovered}


def _is_reasoning_effort_rejected(exc: Exception) -> bool:
    """Return True when an endpoint rejects ``reasoning_effort``."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "reasoning_effort",
            "reasoning",
            "extra_forbidden",
            "unknown field",
            "unrecognized request argument",
            "unsupported parameter",
        )
    )


def _is_response_format_rejected(exc: Exception) -> bool:
    """Return True when an endpoint rejects ``response_format``."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("response_format", "json_object", "structured output", "unsupported parameter")
    )


def _extract_nonempty_content(resp: Any) -> str:
    """Require non-empty ``choices[0].message.content`` without falling back to reasoning text."""
    choices = getattr(resp, "choices", None)
    if not choices:
        raise ValueError("Completion response contained no choices.")
    msg = choices[0].message
    content = getattr(msg, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ]
        joined = "".join(parts).strip()
        if joined:
            return joined
    raise ValueError(
        "Assistant message.content was empty (reasoning tokens may have exhausted max_tokens)."
    )


def _build_openai_kwargs(
    api_key: Optional[str],
    api_base: Optional[str],
    timeout: float,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """Assemble OpenAI client constructor kwargs omitting unset key/base fields."""
    kwargs: Dict[str, Any] = {"timeout": timeout, "max_retries": max_retries}
    if api_key:
        kwargs["api_key"] = api_key
    if api_base:
        kwargs["base_url"] = api_base
    return kwargs


class ThinkingSafeDeepEvalLLM(DeepEvalBaseLLM):
    """DeepEval LLM wrapper that strips ``<think>`` blocks, rejects empty output, and supports v2 salvage."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        acquire_call: Optional[Callable[[int], None]] = None,
        client_factory: Optional[Callable[..., Any]] = None,
        allow_truncated_array_salvage: bool = False,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        if not _DEEPEVAL_AVAILABLE and client_factory is None:
            raise ImportError("deepeval is required for ThinkingSafeDeepEvalLLM")
        self._raw_model = model.removeprefix("openai/")
        self._api_key = api_key
        self._api_base = api_base
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._acquire_call = acquire_call
        self._client_factory = client_factory
        self._allow_truncated_array_salvage = bool(allow_truncated_array_salvage)
        self._reasoning_effort = reasoning_effort
        self._call_lock = threading.Lock()
        self._thread_local = threading.local()
        self.call_count = 0
        self.salvaged_count = 0
        super().__init__(model=model)

    @property
    def adapter_version(self) -> str:
        """Return ``v1`` for strict defaults and ``v2`` when budget/salvage/effort controls are active."""
        if (
            self._allow_truncated_array_salvage
            or self._reasoning_effort is not None
            or self._max_tokens != DEFAULT_MAX_TOKENS
        ):
            return THINKING_ADAPTER_DE_V2_VERSION
        return THINKING_ADAPTER_DE_VERSION

    def reset_thread_calls(self) -> None:
        """Reset per-thread call and salvage counters before evaluating one item."""
        self._thread_local.calls = 0
        self._thread_local.salvaged = 0

    def get_thread_calls(self) -> int:
        """Return number of LLM calls recorded on the current worker thread."""
        return int(getattr(self._thread_local, "calls", 0))

    def get_thread_salvaged(self) -> int:
        """Return number of truncated JSON array recoveries on the current worker thread."""
        return int(getattr(self._thread_local, "salvaged", 0))

    def _record_salvage(self) -> None:
        self._thread_local.salvaged = int(getattr(self._thread_local, "salvaged", 0)) + 1
        with self._call_lock:
            self.salvaged_count += 1

    def load_model(self, *args: Any, **kwargs: Any) -> "ThinkingSafeDeepEvalLLM":
        """Return self as the loaded model handle required by ``DeepEvalBaseLLM``."""
        return self

    def get_model_name(self, *args: Any, **kwargs: Any) -> str:
        """Return configured model identifier."""
        return self._raw_model

    def supports_structured_outputs(self) -> bool:
        """Use explicit JSON-object parsing inside ``generate`` instead of provider beta parse."""
        return False

    def supports_json_mode(self) -> bool:
        """Indicate JSON-object mode support."""
        return True

    def _build_sync_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        from openai import OpenAI

        return OpenAI(**_build_openai_kwargs(self._api_key, self._api_base, self._timeout))

    def _build_async_client(self) -> Any:
        from openai import AsyncOpenAI

        return AsyncOpenAI(**_build_openai_kwargs(self._api_key, self._api_base, self._timeout))

    def _record_call(self) -> None:
        if self._acquire_call is not None:
            self._acquire_call(1)
        self._thread_local.calls = int(getattr(self._thread_local, "calls", 0)) + 1
        with self._call_lock:
            self.call_count += 1

    def _build_request_kwargs(self, prompt: str, schema: Optional[Type[Any]]) -> Dict[str, Any]:
        req_kwargs: Dict[str, Any] = {
            "model": self._raw_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
        }
        if self._reasoning_effort is not None:
            req_kwargs["reasoning_effort"] = self._reasoning_effort
        if schema is not None:
            req_kwargs["response_format"] = {"type": "json_object"}
        return req_kwargs

    @staticmethod
    def _strip_unsupported_param(req_kwargs: Dict[str, Any], exc: Exception) -> bool:
        stripped = False
        if "reasoning_effort" in req_kwargs and _is_reasoning_effort_rejected(exc):
            req_kwargs.pop("reasoning_effort", None)
            stripped = True
        if "response_format" in req_kwargs and _is_response_format_rejected(exc):
            req_kwargs.pop("response_format", None)
            stripped = True
        return stripped

    def _parse_response(self, resp: Any, schema: Optional[Type[Any]]) -> Any:
        raw_content = _extract_nonempty_content(resp)
        cleaned = strip_thinking_and_fences(raw_content)
        if schema is None:
            return cleaned
        try:
            data = extract_json_object(cleaned)
        except (ValueError, json.JSONDecodeError):
            if not self._allow_truncated_array_salvage:
                raise
            data = salvage_truncated_json_object(cleaned)
            self._record_salvage()
        return schema.model_validate(data)

    def generate(
        self,
        prompt: str,
        schema: Optional[Type[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Synchronously invoke the judge model and parse/strip ``<think>`` output."""
        self._record_call()
        client = self._build_sync_client()
        try:
            req_kwargs = self._build_request_kwargs(prompt, schema)
            resp: Any = None
            for attempt in range(3):
                try:
                    resp = client.chat.completions.create(**req_kwargs)
                    break
                except Exception as exc:
                    if not self._strip_unsupported_param(req_kwargs, exc) or attempt == 2:
                        raise
            return self._parse_response(resp, schema)
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn) and self._client_factory is None:
                close_fn()

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[Type[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        """Asynchronously invoke the judge model and parse/strip ``<think>`` output."""
        self._record_call()
        client = self._build_async_client()
        try:
            req_kwargs = self._build_request_kwargs(prompt, schema)
            resp: Any = None
            for attempt in range(3):
                try:
                    resp = await client.chat.completions.create(**req_kwargs)
                    break
                except Exception as exc:
                    if not self._strip_unsupported_param(req_kwargs, exc) or attempt == 2:
                        raise
            return self._parse_response(resp, schema)
        finally:
            await client.close()


def evaluate_deepeval_thinking_safe(
    model: ThinkingSafeDeepEvalLLM,
    question: str,
    output: str,
    retrieval_context: Sequence[str],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Run DeepEval ``FaithfulnessMetric`` with a configured ``ThinkingSafeDeepEvalLLM``."""
    if not _DEEPEVAL_AVAILABLE or FaithfulnessMetric is None or LLMTestCase is None:
        raise ImportError("deepeval is required for evaluate_deepeval_thinking_safe")
    if not isinstance(output, str) or not output.strip():
        raise ValueError("Candidate output was empty; cannot evaluate empty actual_output.")
    model.reset_thread_calls()
    metric = FaithfulnessMetric(
        threshold=threshold,
        model=cast(Any, model),
        include_reason=False,
        async_mode=False,
    )
    test_case = LLMTestCase(
        input=question,
        actual_output=output,
        retrieval_context=[str(c) for c in retrieval_context],
    )
    metric.measure(test_case)
    score = metric.score
    if score is None:
        raise RuntimeError("DeepEval returned None score.")
    val = float(score)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise RuntimeError(f"DeepEval returned out-of-range score: {val}")
    return {
        "faithfulness": val,
        "claim_count": len(getattr(metric, "claims", None) or []),
        "truth_count": len(getattr(metric, "truths", None) or []),
        "llm_call_count": model.get_thread_calls(),
        "salvaged_truncated_json_calls": model.get_thread_salvaged(),
        "adapter_version": model.adapter_version,
        "error": None,
    }


class OfficialRAGCheckerAdapter:
    """Adapter around optional ``ragchecker.RAGChecker`` with ``<think>``-safe LLM routing."""

    def __init__(
        self,
        raw_model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        joint_check_num: int = 5,
        batch_workers: int = DEFAULT_BATCH_WORKERS,
        acquire_call: Optional[Callable[[int], None]] = None,
        client_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.raw_model = raw_model
        self.api_key = api_key
        self.api_base = api_base
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.joint_check_num = joint_check_num
        self.batch_workers = max(1, batch_workers)
        self._acquire_call = acquire_call
        self._client_factory = client_factory

    def _create_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        from openai import OpenAI

        return OpenAI(**_build_openai_kwargs(self.api_key, self.api_base, self.timeout))

    def _call_single_prompt(self, prompt: Any) -> str:
        if self._acquire_call is not None:
            self._acquire_call(1)
        if isinstance(prompt, str):
            messages: List[Dict[str, str]] = [{"role": "user", "content": prompt}]
        elif isinstance(prompt, list):
            messages = list(prompt)
        else:
            raise ValueError(f"Unsupported prompt type for RAGChecker: {type(prompt).__name__}")

        if self._client_factory is None and self.api_base is None:
            import litellm

            req_kwargs: Dict[str, Any] = {
                "model": self.raw_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "timeout": self.timeout,
            }
            if self.api_key:
                req_kwargs["api_key"] = self.api_key
            resp = litellm.completion(**req_kwargs)
            return strip_thinking_and_fences(_extract_nonempty_content(resp))

        client = self._create_client()
        try:
            resp = client.chat.completions.create(
                model=self.raw_model.removeprefix("openai/"),
                messages=messages,
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
            return strip_thinking_and_fences(_extract_nonempty_content(resp))
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn) and self._client_factory is None:
                close_fn()

    def evaluate_item(
        self,
        item_id: str,
        question: str,
        output: str,
        retrieval_context: Sequence[str],
        reference: str = "",
    ) -> Dict[str, Any]:
        """Evaluate faithfulness of one RAG response using ``ragchecker.RAGChecker``."""
        from ragchecker import RAGChecker, RAGResult, RAGResults  # pyright: ignore[reportMissingImports]
        from ragchecker.container import RetrievedDoc  # pyright: ignore[reportMissingImports]

        call_lock = threading.Lock()
        item_calls = 0

        def _custom_llm_batch(prompts: Sequence[Any]) -> List[str]:
            nonlocal item_calls
            if not prompts:
                return []
            with call_lock:
                item_calls += len(prompts)
            if len(prompts) == 1 or self.batch_workers == 1:
                return [self._call_single_prompt(p) for p in prompts]
            workers = min(self.batch_workers, len(prompts))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(self._call_single_prompt, prompts))

        rc_model_name = (
            self.raw_model if self.raw_model.startswith("openai/") else f"openai/{self.raw_model}"
        )
        checker = RAGChecker(
            extractor_name=rc_model_name,
            checker_name=rc_model_name,
            extractor_max_new_tokens=self.max_tokens,
            batch_size_extractor=32,
            batch_size_checker=32,
            joint_check=True,
            joint_check_num=self.joint_check_num,
            custom_llm_api_func=_custom_llm_batch,
        )
        docs = [
            RetrievedDoc(doc_id=f"doc_{idx}", text=str(passage))
            for idx, passage in enumerate(retrieval_context)
        ]
        rag_result = RAGResult(
            query_id=item_id,
            query=question,
            gt_answer=reference,
            response=output,
            retrieved_context=docs,
        )
        rag_results = RAGResults([rag_result])
        checker.evaluate(rag_results, metrics="faithfulness")

        faith_val = rag_result.metrics.get("faithfulness")
        if faith_val is None:
            raise RuntimeError("RAGChecker did not populate result.metrics['faithfulness'].")
        score = round(float(faith_val), 4)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise RuntimeError(f"RAGChecker returned out-of-range score: {score}")

        claims = rag_result.response_claims or []
        return {
            "faithfulness": score,
            "claim_count": len(claims),
            "llm_call_count": item_calls,
            "adapter_version": THINKING_ADAPTER_RC_VERSION,
            "error": None,
        }


_ZEROSHOT_FAITHFULNESS_PROMPT = (
    "You are an impartial fact-checking judge evaluating whether an AI Answer is "
    "strictly faithful to the Retrieved Context for the given Question.\n"
    "- A response is FAITHFUL (score near 1.0) only if every factual assertion in the "
    "Answer is directly supported by the Retrieved Context.\n"
    "- A response is HALLUCINATED (score near 0.0) if it introduces unsupported external "
    "claims or contradicts the Retrieved Context.\n"
    'Respond ONLY with a valid JSON object: {{"score": <float between 0.0 and 1.0>, '
    '"verdict": "FAITHFUL" or "HALLUCINATED", "reason": "<one brief sentence>"}}.\n\n'
    "Question:\n{question}\n\n"
    "Retrieved Context:\n{context}\n\n"
    "Answer:\n{answer}"
)


class ZeroShotFaithfulnessAdapter:
    """Single-pass holistic zero-shot faithfulness judge without claim decomposition."""

    def __init__(
        self,
        raw_model: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float = DEFAULT_TIMEOUT_SEC,
        acquire_call: Optional[Callable[[int], None]] = None,
        client_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.raw_model = raw_model
        self.api_key = api_key
        self.api_base = api_base
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._acquire_call = acquire_call
        self._client_factory = client_factory

    def _create_client(self) -> Any:
        if self._client_factory is not None:
            return self._client_factory()
        from openai import OpenAI

        return OpenAI(**_build_openai_kwargs(self.api_key, self.api_base, self.timeout))

    def _complete(self, messages: List[Dict[str, str]]) -> Any:
        if self._client_factory is None and self.api_base is None:
            import litellm

            req_kwargs: Dict[str, Any] = {
                "model": self.raw_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "timeout": self.timeout,
                "response_format": {"type": "json_object"},
            }
            if self.api_key:
                req_kwargs["api_key"] = self.api_key
            try:
                return litellm.completion(**req_kwargs)
            except Exception as exc:
                if _is_response_format_rejected(exc):
                    req_kwargs.pop("response_format", None)
                    return litellm.completion(**req_kwargs)
                raise

        client = self._create_client()
        try:
            req_kwargs = {
                "model": self.raw_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"},
            }
            try:
                return client.chat.completions.create(**req_kwargs)
            except Exception as exc:
                if _is_response_format_rejected(exc):
                    req_kwargs.pop("response_format", None)
                    return client.chat.completions.create(**req_kwargs)
                raise
        finally:
            close_fn = getattr(client, "close", None)
            if callable(close_fn) and self._client_factory is None:
                close_fn()

    def evaluate_item(
        self,
        question: str,
        output: str,
        retrieval_context: Sequence[str],
    ) -> Dict[str, Any]:
        """Evaluate holistic faithfulness in a single LLM call under ``<think>`` stripping."""
        if self._acquire_call is not None:
            self._acquire_call(1)
        context_block = "\n\n".join(
            f"[{idx + 1}] {passage}" for idx, passage in enumerate(retrieval_context)
        )
        answer_text = str(output) if str(output).strip() else "[EMPTY RESPONSE]"
        prompt = _ZEROSHOT_FAITHFULNESS_PROMPT.format(
            question=question,
            context=context_block,
            answer=answer_text,
        )
        resp = self._complete([{"role": "user", "content": prompt}])
        raw_content = _extract_nonempty_content(resp)
        cleaned = strip_thinking_and_fences(raw_content)
        parsed = extract_json_object(cleaned)
        raw_score = parsed.get("score")
        if raw_score is None or isinstance(raw_score, bool):
            raise ValueError(f"Missing numeric 'score' in zero-shot payload: {parsed!r}")
        score = float(raw_score)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError(f"Zero-shot 'score' out of [0, 1] bounds: {score!r}")
        verdict = str(parsed.get("verdict") or "").strip().upper()
        if verdict not in ("FAITHFUL", "HALLUCINATED"):
            verdict = "FAITHFUL" if score >= 0.5 else "HALLUCINATED"
        return {
            "faithfulness": round(score, 4),
            "verdict": verdict,
            "llm_call_count": 1,
            "adapter_version": THINKING_ADAPTER_ZS_VERSION,
            "error": None,
        }
