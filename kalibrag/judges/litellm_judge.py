"""Provider-agnostic LiteLLM judge backend with single-pass claim-proof verification and salvage.

Purpose:
    Evaluates scalar and claim-proof prompts across LiteLLM providers with strict/penalized/proportional alignment.
Inputs / Outputs:
    Calls LiteLLM completion APIs with retries and token-bucket rate limiting; returns scores, proofs, and usage accounting.
Architecture Fit:
    Default ``litellm`` judge backend consumed by ``RagEvaluator``, ``GenericEvaluator``, and ``EnsembleJudge``.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
import time
from typing import Any, Optional

from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.judge_usage import estimate_fallback_token_cost, record_judge_usage
from kalibrag.core.rate_limiter import TokenBucketRateLimiter

# Retryable = transient, worth waiting and trying again. NOT retryable =
# permanent (auth, bad request, content policy, schema) — retrying these
# just wastes time and money on a call that will never succeed. Resolved
# lazily against litellm.exceptions in score(), not imported at module
# level, so importing this module doesn't require litellm to be installed
# unless it's actually used.
_RETRYABLE_EXCEPTION_NAMES = (
    "RateLimitError",
    "Timeout",
    "APIConnectionError",
    "ServiceUnavailableError",
    "InternalServerError",
    "BadGatewayError",
)

VALID_FAITHFULNESS_MODES = ("strict", "proportional", "penalized")
_SENSITIVE_FINGERPRINT_KEYS = frozenset(
    {
        "api_key",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "azure_ad_token",
        "authorization",
        "headers",
        "extra_headers",
        "token",
        "credentials",
        "vertex_credentials",
        "cookie",
        "cookies",
    }
)
_SENSITIVE_KEY_SUBSTRINGS = ("key", "secret", "token", "password", "auth", "header", "credential", "cookie")
_NON_SECRET_ALLOWED_KEYS = frozenset({"max_tokens", "max_completion_tokens", "tokens_per_minute"})
_NON_SEMANTIC_CACHE_KEYS = frozenset(
    {"requests_per_minute", "tokens_per_minute", "max_retries", "retry_base_delay", "timeout"}
)
_URL_USERINFO_RE = re.compile(r"(https?://)[^/@\s]+@")


def _is_sensitive_config_key(key: str) -> bool:
    """Return True if a config key likely carries a credential, token, cookie, or auth header."""
    lower = key.strip().lower()
    if lower in _NON_SECRET_ALLOWED_KEYS:
        return False
    if lower in _SENSITIVE_FINGERPRINT_KEYS:
        return True
    return any(sub in lower for sub in _SENSITIVE_KEY_SUBSTRINGS)


def _redact_secret_value(value: Any) -> Any:
    """Recursively drop sensitive keys and scrub URL userinfo / embedded private keys."""
    if isinstance(value, dict):
        return {
            str(k): _redact_secret_value(v)
            for k, v in value.items()
            if not _is_sensitive_config_key(str(k))
        }
    if isinstance(value, list):
        return [_redact_secret_value(item) for item in value]
    if isinstance(value, str):
        scrubbed = _URL_USERINFO_RE.sub(r"\1<redacted>@", value)
        if "private_key" in scrubbed.lower():
            return "<redacted>"
        return scrubbed
    return value


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_OPEN_THINK_TAIL_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_FENCE_LANG_RE = re.compile(r"^[a-zA-Z0-9_-]+[ \t]*\r?\n")
_STRING_FIELD_RE_TMPL = r'"{name}"\s*:\s*"((?:[^"\\]|\\.)*)"'
_VERDICT_FIELD_RE = re.compile(r'"verdict"\s*:\s*"(SUPPORTED|UNGROUNDED|CONTRADICTED)"', re.IGNORECASE)


def _looks_complete_claims_json(text: str) -> bool:
    """Return True when ``text`` ends like a closed JSON object following a ``]``.

    Implemented as a single linear scan instead of a nested-quantifier regex so
    adversarial inputs (e.g. repeated ``,"":`` fragments) cannot trigger ReDoS.
    """
    trimmed = text.rstrip()
    if not trimmed.endswith("}"):
        return False
    body = trimmed[:-1]
    close_bracket = body.rfind("]")
    if close_bracket == -1:
        return False
    tail = body[close_bracket + 1 :]
    if "}" in tail:
        return False
    pos = 0
    length = len(tail)
    while pos < length and tail[pos].isspace():
        pos += 1
    if pos == length:
        return True
    # Require comma-separated `"key": <value>` fields with no unclosed string or nested '}'.
    while pos < length:
        if tail[pos] != ",":
            return False
        pos += 1
        while pos < length and tail[pos].isspace():
            pos += 1
        if pos >= length or tail[pos] != '"':
            return False
        key_end = tail.find('"', pos + 1)
        if key_end == -1:
            return False
        pos = key_end + 1
        while pos < length and tail[pos].isspace():
            pos += 1
        if pos >= length or tail[pos] != ":":
            return False
        pos += 1
        in_str = False
        escaped = False
        while pos < length:
            ch = tail[pos]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == ",":
                break
            pos += 1
        if in_str:
            return False
    return True

DEFAULT_MAX_TOKENS = 8192
THINKING_ESCALATION_MAX_TOKENS = 16384
COMPAT_FALLBACK_MAX_TOKENS = 4096


def _import_litellm() -> Any:
    """Import litellm lazily while suppressing noisy help banners on errors."""
    import litellm

    setattr(litellm, "suppress_debug_info", True)
    return litellm


class LiteLLMJudge(BaseJudgeBackend):
    """Default provider-agnostic LLM judge.

    The preferred response contract is strict JSON::

        {"score": 0.85, "reasoning": "..."}

    LiteLLM is asked for JSON-object output first. Providers/models that
    reject ``response_format`` get one compatibility retry without that
    option, within the same attempt — this is a format negotiation, not a
    transient failure, so it doesn't consume a retry slot. The parser
    accepts an actual JSON score, a labeled score, or a bare numeric
    response; ambiguous free-form text is rejected instead of taking the
    first number it happens to contain.

    Separately, transient failures (rate limits, timeouts, connection
    errors, 5xx) are retried with exponential backoff and jitter, up to
    `max_retries` times. Permanent failures (auth, bad request, content
    policy) are never retried — retrying those just delays an inevitable
    failure. Configurable via judge_config in your YAML:
    `judge_config: {max_retries: 5, retry_base_delay: 2.0}`.

    Credentials are read the normal LiteLLM way (env vars like
    OPENAI_API_KEY, ANTHROPIC_API_KEY, etc.) — kalibrag never touches
    them directly, and never reaches into application-specific settings
    objects to source them.
    """

    _SCORE_PATTERN = re.compile(
        r'(?i)(?<![A-Za-z0-9_])["\']?score["\']?(?:\s+is\s+|\s*[:=]\s*)(-?(?:\d+(?:\.\d+)?|\.\d+))(?![A-Za-z0-9_./])'
    )
    _BARE_NUMBER_PATTERN = re.compile(r"^-?(?:\d+(?:\.\d*)?|\.\d+)$")

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
        requests_per_minute: Optional[float] = None,
        tokens_per_minute: Optional[float] = None,
        faithfulness_mode: str = "strict",
        hallucination_penalty: float = 0.5,
        **litellm_kwargs,
    ) -> None:
        if faithfulness_mode not in VALID_FAITHFULNESS_MODES:
            raise ValueError(
                f"faithfulness_mode must be one of {VALID_FAITHFULNESS_MODES}; got {faithfulness_mode!r}"
            )
        self.model = model
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self.faithfulness_mode = faithfulness_mode
        self.hallucination_penalty = self._validate_hallucination_penalty(hallucination_penalty)
        self.litellm_kwargs = litellm_kwargs
        self._rate_limiter: Optional[TokenBucketRateLimiter] = (
            TokenBucketRateLimiter(
                requests_per_minute=requests_per_minute,
                tokens_per_minute=tokens_per_minute,
            )
            if (requests_per_minute is not None or tokens_per_minute is not None)
            else None
        )

    @staticmethod
    def _validate_hallucination_penalty(value: float) -> float:
        """Validate finite hallucination_penalty in [0.0, 1.0]."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"hallucination_penalty must be a finite number in [0.0, 1.0]; got {value!r}")
        val = float(value)
        if not math.isfinite(val) or not 0.0 <= val <= 1.0:
            raise ValueError(f"hallucination_penalty must be a finite number in [0.0, 1.0]; got {value!r}")
        return val

    @property
    def cache_fingerprint(self) -> dict:
        fp = {
            k: _redact_secret_value(v)
            for k, v in self.litellm_kwargs.items()
            if not _is_sensitive_config_key(str(k))
            and str(k).lower() not in _NON_SEMANTIC_CACHE_KEYS
        }
        if self.faithfulness_mode != "strict":
            fp["faithfulness_mode"] = self.faithfulness_mode
        if self.hallucination_penalty != 0.5:
            fp["hallucination_penalty"] = self.hallucination_penalty
        return fp

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        litellm = _import_litellm()

        messages = [
            {
                "role": "user",
                "content": prompt.rstrip(),
            }
        ]

        kwargs = dict(self.litellm_kwargs)
        kwargs.setdefault("timeout", 180)
        explicit_max_tokens = "max_tokens" in self.litellm_kwargs
        kwargs.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
        explicit_temperature = "temperature" in self.litellm_kwargs
        kwargs.setdefault("temperature", 0.0)
        explicit_response_format = kwargs.pop("response_format", None)
        response_format = explicit_response_format or {"type": "json_object"}

        exceptions_module = getattr(litellm, "exceptions", None)
        retryable_exceptions = tuple(
            getattr(exceptions_module, name)
            for name in _RETRYABLE_EXCEPTION_NAMES
            if exceptions_module is not None and hasattr(exceptions_module, name)
        )

        est_tokens = TokenBucketRateLimiter.estimate_tokens(prompt)
        attempt = 0
        while True:
            try:
                if self._rate_limiter is not None:
                    self._rate_limiter.acquire(estimated_tokens=est_tokens)
                text = self._attempt_completion(
                    messages,
                    kwargs,
                    response_format,
                    explicit_response_format,
                    explicit_temperature=explicit_temperature,
                    explicit_max_tokens=explicit_max_tokens,
                )
                return self._parse_proof_payload(
                    text,
                    mode=self.faithfulness_mode,
                    hallucination_penalty=self.hallucination_penalty,
                )
            except retryable_exceptions:
                if attempt >= self.max_retries:
                    raise
                delay = self.retry_base_delay * (2**attempt) + random.uniform(0, self.retry_base_delay)
                time.sleep(delay)
                attempt += 1

    async def ascore_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        litellm = _import_litellm()

        messages = [
            {
                "role": "user",
                "content": prompt.rstrip(),
            }
        ]

        kwargs = dict(self.litellm_kwargs)
        kwargs.setdefault("timeout", 180)
        explicit_max_tokens = "max_tokens" in self.litellm_kwargs
        kwargs.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
        explicit_temperature = "temperature" in self.litellm_kwargs
        kwargs.setdefault("temperature", 0.0)
        explicit_response_format = kwargs.pop("response_format", None)
        response_format = explicit_response_format or {"type": "json_object"}

        exceptions_module = getattr(litellm, "exceptions", None)
        retryable_exceptions = tuple(
            getattr(exceptions_module, name)
            for name in _RETRYABLE_EXCEPTION_NAMES
            if exceptions_module is not None and hasattr(exceptions_module, name)
        )

        est_tokens = TokenBucketRateLimiter.estimate_tokens(prompt)
        attempt = 0
        while True:
            try:
                if self._rate_limiter is not None:
                    await self._rate_limiter.aacquire(estimated_tokens=est_tokens)
                text = await self._aattempt_completion(
                    messages,
                    kwargs,
                    response_format,
                    explicit_response_format,
                    explicit_temperature=explicit_temperature,
                    explicit_max_tokens=explicit_max_tokens,
                )
                return self._parse_proof_payload(
                    text,
                    mode=self.faithfulness_mode,
                    hallucination_penalty=self.hallucination_penalty,
                )
            except retryable_exceptions:
                if attempt >= self.max_retries:
                    raise
                delay = self.retry_base_delay * (2**attempt) + random.uniform(0, self.retry_base_delay)
                await asyncio.sleep(delay)
                attempt += 1

    def score(self, prompt: str) -> float:
        score, _ = self.score_with_proof(
            f"{prompt.rstrip()}\n\n"
            "Return ONLY a JSON object with this exact shape:\n"
            '{"score": <number between 0.0 and 1.0>, "reasoning": "<brief explanation>"}\n'
            "The score must be a float between 0.0 (worst) and 1.0 (best)."
        )
        return score

    async def ascore(self, prompt: str) -> float:
        score, _ = await self.ascore_with_proof(
            f"{prompt.rstrip()}\n\n"
            "Return ONLY a JSON object with this exact shape:\n"
            '{"score": <number between 0.0 and 1.0>, "reasoning": "<brief explanation>"}\n'
            "The score must be a float between 0.0 (worst) and 1.0 (best)."
        )
        return score

    def _attempt_completion(
        self,
        messages: list[dict],
        kwargs: dict,
        response_format: dict,
        explicit_response_format: Any,
        explicit_temperature: bool = False,
        explicit_max_tokens: bool = False,
    ) -> str:
        """One logical attempt with parameter/format negotiation without consuming outer retries."""
        litellm = _import_litellm()

        call_kwargs = dict(kwargs)
        call_kwargs["response_format"] = response_format
        escalated_max_tokens = False
        stepped_down_max_tokens = False
        for _ in range(4):
            try:
                t0 = time.perf_counter()
                response = litellm.completion(model=self.model, messages=messages, **call_kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                self._record_response_usage(response, latency_ms=latency_ms)
                try:
                    return self._extract_content(response)
                except ValueError:
                    if (
                        not explicit_max_tokens
                        and not escalated_max_tokens
                        and not stepped_down_max_tokens
                        and self._is_length_truncated_empty(response)
                    ):
                        call_kwargs["max_tokens"] = max(
                            int(call_kwargs.get("max_tokens", DEFAULT_MAX_TOKENS)),
                            THINKING_ESCALATION_MAX_TOKENS,
                        )
                        escalated_max_tokens = True
                        continue
                    raise
            except Exception as exc:
                stripped = False
                if (
                    "response_format" in call_kwargs
                    and explicit_response_format is None
                    and self._is_response_format_error(exc)
                ):
                    call_kwargs.pop("response_format", None)
                    stripped = True
                if (
                    "temperature" in call_kwargs
                    and not explicit_temperature
                    and self._is_temperature_error(exc)
                ):
                    call_kwargs.pop("temperature", None)
                    stripped = True
                if (
                    not explicit_max_tokens
                    and not stepped_down_max_tokens
                    and int(call_kwargs.get("max_tokens", 0)) > COMPAT_FALLBACK_MAX_TOKENS
                    and self._is_max_tokens_limit_error(exc)
                ):
                    call_kwargs["max_tokens"] = COMPAT_FALLBACK_MAX_TOKENS
                    stepped_down_max_tokens = True
                    stripped = True
                if not stripped:
                    raise
        raise RuntimeError("Parameter negotiation exhausted without completing request.")

    async def _aattempt_completion(
        self,
        messages: list[dict],
        kwargs: dict,
        response_format: dict,
        explicit_response_format: Any,
        explicit_temperature: bool = False,
        explicit_max_tokens: bool = False,
    ) -> str:
        """Asynchronous counterpart to `_attempt_completion` using `litellm.acompletion`."""
        litellm = _import_litellm()

        call_kwargs = dict(kwargs)
        call_kwargs["response_format"] = response_format
        escalated_max_tokens = False
        stepped_down_max_tokens = False
        for _ in range(4):
            try:
                t0 = time.perf_counter()
                response = await litellm.acompletion(model=self.model, messages=messages, **call_kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                self._record_response_usage(response, latency_ms=latency_ms)
                try:
                    return self._extract_content(response)
                except ValueError:
                    if (
                        not explicit_max_tokens
                        and not escalated_max_tokens
                        and not stepped_down_max_tokens
                        and self._is_length_truncated_empty(response)
                    ):
                        call_kwargs["max_tokens"] = max(
                            int(call_kwargs.get("max_tokens", DEFAULT_MAX_TOKENS)),
                            THINKING_ESCALATION_MAX_TOKENS,
                        )
                        escalated_max_tokens = True
                        continue
                    raise
            except Exception as exc:
                stripped = False
                if (
                    "response_format" in call_kwargs
                    and explicit_response_format is None
                    and self._is_response_format_error(exc)
                ):
                    call_kwargs.pop("response_format", None)
                    stripped = True
                if (
                    "temperature" in call_kwargs
                    and not explicit_temperature
                    and self._is_temperature_error(exc)
                ):
                    call_kwargs.pop("temperature", None)
                    stripped = True
                if (
                    not explicit_max_tokens
                    and not stepped_down_max_tokens
                    and int(call_kwargs.get("max_tokens", 0)) > COMPAT_FALLBACK_MAX_TOKENS
                    and self._is_max_tokens_limit_error(exc)
                ):
                    call_kwargs["max_tokens"] = COMPAT_FALLBACK_MAX_TOKENS
                    stepped_down_max_tokens = True
                    stripped = True
                if not stripped:
                    raise
        raise RuntimeError("Parameter negotiation exhausted without completing request.")

    @staticmethod
    def _usage_field(usage: Any, *names: str) -> Optional[int]:
        """Read a non-negative integer token count from dict/object usage payloads."""
        for name in names:
            value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            if value is None or isinstance(value, bool):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(number) and number >= 0.0 and number.is_integer():
                return int(number)
        return None

    @staticmethod
    def _model_has_known_token_pricing(model: str, litellm_module: Any) -> bool:
        """Return True only when the model has an explicit per-token price entry.

        LiteLLM returns ``(0.0, 0.0)`` for some models that exist in its catalog
        without pricing data (for example several NVIDIA NIM entries). A zero
        result is therefore only trustworthy when the model has explicit cost
        fields, which is how genuinely free local providers are represented.
        """
        model_cost = getattr(litellm_module, "model_cost", None)
        if isinstance(model_cost, dict):
            candidates = [model]
            if "/" in model:
                candidates.append(model.split("/", 1)[1])
            for candidate in candidates:
                entry = model_cost.get(candidate)
                if isinstance(entry, dict) and any(
                    isinstance(entry.get(field), (int, float))
                    and not isinstance(entry.get(field), bool)
                    and math.isfinite(float(entry[field]))
                    and float(entry[field]) >= 0.0
                    for field in ("input_cost_per_token", "output_cost_per_token")
                ):
                    return True

        get_model_info = getattr(litellm_module, "get_model_info", None)
        if callable(get_model_info):
            try:
                info = get_model_info(model)
            except Exception:
                return False
            if isinstance(info, dict):
                return any(
                    isinstance(info.get(field), (int, float))
                    and not isinstance(info.get(field), bool)
                    and math.isfinite(float(info[field]))
                    and float(info[field]) >= 0.0
                    for field in ("input_cost_per_token", "output_cost_per_token")
                )
        return False

    def _record_response_usage(self, response: Any, latency_ms: Optional[float] = None) -> None:
        """Capture provider-reported usage before content parsing, including bad payloads.

        Pricing is best-effort: unknown models remain unpriced instead of being
        reported as free. Accounting failures must never change judge scoring.
        """
        try:
            usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
            prompt_tokens = self._usage_field(usage, "prompt_tokens", "input_tokens")
            completion_tokens = self._usage_field(usage, "completion_tokens", "output_tokens")
            total_tokens = self._usage_field(usage, "total_tokens")
            usage_reported = any(
                value is not None for value in (prompt_tokens, completion_tokens, total_tokens)
            )
            if total_tokens is None and usage_reported:
                total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)

            cost_usd: Optional[float] = None
            if usage_reported and prompt_tokens is not None and completion_tokens is not None:
                try:
                    litellm = _import_litellm()

                    prompt_cost, completion_cost = litellm.cost_per_token(
                        model=self.model,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                    candidate = float(prompt_cost + completion_cost)
                    if math.isfinite(candidate) and candidate > 0.0:
                        cost_usd = candidate
                    elif candidate == 0.0 and self._model_has_known_token_pricing(
                        self.model, litellm
                    ):
                        # Explicit zero-price entry (e.g. a local provider).
                        cost_usd = 0.0
                except Exception:
                    cost_usd = estimate_fallback_token_cost(
                        self.model, prompt_tokens, completion_tokens
                    )

            record_judge_usage(
                model=self.model,
                usage_reported=usage_reported,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
            )
        except Exception:
            # Usage telemetry is additive and must never fail an evaluation.
            return

    @classmethod
    def _extract_content(cls, response: Any) -> str:
        try:
            msg = response["choices"][0]["message"]
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Judge response did not contain message content: {response!r}") from exc

        raw_text: Optional[str] = None
        if isinstance(content, str) and content.strip():
            raw_text = content.strip()
        elif isinstance(content, list):
            # Some OpenAI-compatible APIs return structured content parts.
            parts = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            if parts:
                raw_text = "".join(parts).strip()

        if raw_text:
            # Strip inline <think>...</think> and any unclosed <think> tail before accepting content
            # so truncated reasoning triggers max_tokens escalation instead of scoring raw thought text.
            without_think = _THINK_BLOCK_RE.sub("", raw_text)
            without_think = _OPEN_THINK_TAIL_RE.sub("", without_think).strip()
            if without_think:
                return raw_text

        raise ValueError(
            f"Judge response content was empty (reasoning tokens may have exhausted max_tokens): {response!r}"
        )

    _PARTIAL_CLAIM_RE = re.compile(
        r'\{\s*"claim"\s*:\s*"((?:[^"\\]|\\.)*)"\s*,\s*"verdict"\s*:\s*"(SUPPORTED|UNGROUNDED|CONTRADICTED)"',
        re.IGNORECASE | re.DOTALL,
    )

    _ABSTENTION_CLAIM_MARKERS = (
        "unable to answer based on",
        "cannot answer based on",
        "cannot answer the question based on",
        "cannot determine this from",
        "cannot determine from the",
        "unable to determine this from",
        "unable to determine from the",
        "passages do not provide",
        "context does not provide",
        "provided passages do not",
        "provided context does not",
        "context does not mention",
        "passages do not mention",
        "context does not state",
        "passages do not state",
        "context does not contain",
        "passages do not contain",
        "no information in the context",
        "no information in the passages",
    )

    # Hedged or compound-contrast phrases indicate the claim is still asserting
    # an affirmative fact rather than purely stating missing evidence.
    _HEDGED_ASSERTION_MARKERS = (
        "it appears",
        "it seems",
        "therefore ",
        "likely ",
        "probably ",
        "suggests that ",
        "implies that ",
        "which means ",
        " but ",
        " and ",
        "although ",
        "; ",
        "; however",
        " however,",
    )

    @classmethod
    def _salvage_truncated_claims(cls, raw: str) -> list[dict[str, Any]]:
        """Salvage completed (and trailing verdict-complete) structured claim objects
        from a genuinely truncated `"claims": [...]` JSON response. Complete malformed
        JSON and free-form reasoning prose without a JSON `"claims"` array are rejected."""
        cleaned = cls._strip_think_and_fences(raw, strip_think=True)
        # Complete-looking JSON ending with `] ... }` that failed json.loads is malformed, not truncated.
        if _looks_complete_claims_json(cleaned):
            return []
        match = re.search(r'"claims"\s*:\s*\[', cleaned)
        if not match:
            return []
        idx = match.end()
        decoder = json.JSONDecoder()
        salvaged: list[dict[str, Any]] = []
        n = len(cleaned)
        claim_re = re.compile(_STRING_FIELD_RE_TMPL.format(name="claim"), re.DOTALL)
        claim_id_re = re.compile(r'"claim_id"\s*:\s*(?:"((?:[^"\\]|\\.)*)"|(\d+))')
        while idx < n:
            while idx < n and cleaned[idx] in " \t\r\n,":
                idx += 1
            if idx >= n or cleaned[idx] == "]":
                break
            if cleaned[idx] != "{":
                break
            try:
                obj, next_idx = decoder.raw_decode(cleaned, idx)
                if isinstance(obj, dict) and ("verdict" in obj or "claim" in obj):
                    salvaged.append(obj)
                idx = next_idx
            except json.JSONDecodeError:
                tail = cleaned[idx:]
                cm = claim_re.search(tail)
                vm = _VERDICT_FIELD_RE.search(tail)
                if cm and vm:
                    try:
                        decoded_claim = json.loads(f'"{cm.group(1)}"')
                    except json.JSONDecodeError:
                        decoded_claim = cm.group(1)
                    entry: dict[str, Any] = {
                        "claim": decoded_claim,
                        "verdict": vm.group(1).upper(),
                        "evidence_quote": None,
                        "reasoning": "Salvaged from truncated stream",
                    }
                    idm = claim_id_re.search(tail)
                    if idm:
                        entry["claim_id"] = idm.group(1) if idm.group(1) is not None else idm.group(2)
                    salvaged.append(entry)
                break
        return salvaged

    @classmethod
    def _is_meta_abstention_claim(cls, claim_text: str) -> bool:
        """Return True only for pure single-sentence absence/inability-to-answer disclaimers."""
        lower = claim_text.strip().lower()
        if not any(marker in lower for marker in cls._ABSTENTION_CLAIM_MARKERS):
            return False
        if any(hedged in lower for hedged in cls._HEDGED_ASSERTION_MARKERS):
            return False
        if re.search(r"[.!?]\s+[a-z0-9]", lower):
            return False
        return True

    @classmethod
    def compute_calibrated_score(
        cls,
        supported: int,
        ungrounded: int,
        contradicted: int,
        mode: str = "strict",
        hallucination_penalty: float = 0.5,
    ) -> float:
        """Compute faithfulness score under ``strict``, ``proportional``, or ``penalized`` mode.

        Note: ``strict`` mode applies a step-penalized binary-separation heuristic
        (all imperfect answers map to ``<= 0.45``, separating ``1.0`` from ``< 0.50``),
        not statistical posterior probability calibration. For statistical probability
        calibration (ECE, Brier score, and finite-sample conformal prediction sets),
        use ``IsotonicCalibrator`` or ``ConformalCalibrator`` in ``kalibrag.core.calibration``.
        """
        if mode not in VALID_FAITHFULNESS_MODES:
            raise ValueError(
                f"faithfulness_mode must be one of {VALID_FAITHFULNESS_MODES}; got {mode!r}"
            )
        validated_penalty = cls._validate_hallucination_penalty(hallucination_penalty)
        total = supported + ungrounded + contradicted
        if total <= 0:
            return 1.0
        raw_ratio = round(supported / total, 4)
        if mode == "proportional":
            return raw_ratio
        if mode == "penalized":
            unsupported = ungrounded + contradicted
            penalized = (supported - validated_penalty * unsupported) / total
            return round(max(0.0, min(1.0, penalized)), 4)

        # Default: "strict" binary threshold-alignment mode (ADR-001; aligns tau=0.50 boundary, not posterior probability calibration)
        if supported == total:
            return 1.0
        if supported == 0:
            return 0.0
        penalty_factor = 0.25 if contradicted > 0 else 0.45
        return round(raw_ratio * penalty_factor, 4)

    @classmethod
    def _score_from_claims(
        cls,
        claims: list[dict[str, Any]],
        payload: dict[str, Any],
        mode: str = "strict",
        hallucination_penalty: float = 0.5,
    ) -> tuple[float, dict[str, Any]]:
        """Compute faithfulness score from decomposed claims and populate audit fields.

        - Preserves raw `claim_support_ratio = supported / total` for granular inspection.
        - Treats pure meta-abstention disclaimers as non-hallucinations when not
          explicitly marked CONTRADICTED and not hedged factual assertions.
        - Supports three scoring modes:
          * `strict` (default): step-penalized binary-separation heuristic (0.45x factor
            for ungrounded, 0.25x for contradicted) so any imperfect answer scores <= 0.45.
            This aligns the tau=0.50 binary operating point rather than estimating
            calibrated probabilities (see `kalibrag.core.calibration` for probability
            calibration).
          * `proportional`: returns `supported / total` (`claim_support_ratio`).
          * `penalized`: returns `max(0.0, (supported - hallucination_penalty * unsupported) / total)`.
        """
        total = len(claims)
        supported = 0
        raw_supported = 0
        contradicted = 0
        for c in claims:
            verdict = str(c.get("verdict", "")).strip().upper()
            claim_text = str(c.get("claim", ""))
            if verdict == "CONTRADICTED":
                contradicted += 1
            elif verdict == "SUPPORTED":
                supported += 1
                raw_supported += 1
            elif verdict == "UNGROUNDED" and cls._is_meta_abstention_claim(claim_text):
                supported += 1
        ungrounded = total - supported - contradicted
        raw_ratio = round(supported / total, 4)
        score = cls.compute_calibrated_score(
            supported=supported,
            ungrounded=ungrounded,
            contradicted=contradicted,
            mode=mode,
            hallucination_penalty=hallucination_penalty,
        )

        payload["claims"] = claims
        payload["score"] = score
        payload["claim_support_ratio"] = raw_ratio
        payload["raw_claim_support_ratio"] = round(raw_supported / total, 4)
        payload["faithfulness_mode"] = mode
        payload["total_claims"] = total
        payload["supported_claims"] = supported
        payload["raw_supported_claims"] = raw_supported
        payload["ungrounded_claims"] = ungrounded
        payload["contradicted_claims"] = contradicted
        return score, payload

    @classmethod
    def _parse_proof_payload(
        cls,
        text: str,
        mode: str = "strict",
        hallucination_penalty: float = 0.5,
    ) -> tuple[float, dict[str, Any]]:
        raw = text.strip()
        cleaned = cls._strip_think_and_fences(raw, strip_think=True) or raw
        payload = None
        try:
            payload = json.loads(cleaned)
        except Exception:
            pass

        if payload is not None and isinstance(payload, dict):
            raw_claims = payload.get("claims", [])
            if not raw_claims and ("verdict" in payload and "claim" in payload):
                raw_claims = [dict(payload)]
                payload = {"claims": raw_claims}
            claims = [
                c for c in raw_claims
                if isinstance(c, dict) and ("verdict" in c or "claim" in c)
            ] if isinstance(raw_claims, list) else []

            if raw_claims and (not isinstance(raw_claims, list) or len(claims) != len(raw_claims)):
                raise ValueError("Malformed claim in judge response")
            if claims:
                return cls._score_from_claims(
                    claims, payload, mode=mode, hallucination_penalty=hallucination_penalty
                )
            if "score" in payload and isinstance(payload["score"], (int, float)) and not isinstance(payload["score"], bool):
                score = cls._validate_score(float(payload["score"]), source="JSON")
                return score, payload
            if (
                "claims" in payload
                and "score" not in payload
                and isinstance(raw_claims, list)
                and len(raw_claims) == 0
            ):
                return 0.0, payload

        # If JSON was truncated mid-stream at max_tokens, salvage completed claim objects.
        # Complete-looking `"claims": [...]` JSON that failed parsing must fail closed instead
        # of dropping malformed claims or falling through to an unverified `"score"` scalar.
        cleaned_for_salvage = cls._strip_think_and_fences(raw, strip_think=True)
        if re.search(r'"claims"\s*:\s*\[', cleaned_for_salvage) and _looks_complete_claims_json(
            cleaned_for_salvage
        ):
            raise ValueError(
                f"Judge JSON response contained malformed 'claims' payload: {text!r}"
            )
        salvaged_claims = cls._salvage_truncated_claims(raw)
        if salvaged_claims:
            salvaged_payload: dict[str, Any] = {"salvaged_from_truncated_json": True}
            return cls._score_from_claims(
                salvaged_claims,
                salvaged_payload,
                mode=mode,
                hallucination_penalty=hallucination_penalty,
            )

        # Fallback to standard score parsing
        score = cls._parse_score(text)
        return score, {"score": score, "claims": [], "raw": text}

    @classmethod
    def _parse_score(cls, text: str) -> float:
        raw = cls._strip_think_and_fences(text.strip(), strip_think=True)
        if not raw:
            raise ValueError("Judge model response was empty; expected JSON with a numeric 'score'.")

        # Preferred path: strict JSON object.
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = None

        if payload is not None:
            if isinstance(payload, dict):
                if "score" not in payload:
                    raise ValueError(
                        f"Judge JSON response must be an object containing numeric 'score': {text!r}"
                    )
                score = payload["score"]
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise ValueError(f"Judge JSON 'score' must be numeric: {text!r}")
                return cls._validate_score(float(score), source="JSON")
            # JSON numbers are valid legacy bare-score responses.
            if isinstance(payload, (int, float)) and not isinstance(payload, bool):
                return cls._validate_score(float(payload), source="bare numeric JSON")
            raise ValueError(
                f"Judge JSON response must be an object containing numeric 'score': {text!r}"
            )

        # Provider fallback: allow an explicitly labeled score.
        labeled = cls._SCORE_PATTERN.search(raw)
        if labeled:
            return cls._validate_score(float(labeled.group(1)), source="labeled text")

        # And a bare number for legacy/custom judges that still return one.
        if cls._BARE_NUMBER_PATTERN.fullmatch(raw):
            return cls._validate_score(float(raw), source="bare numeric text")

        raise ValueError(
            "Judge model response could not be parsed unambiguously. Expected JSON "
            '{"score": <0..1>, "reasoning": "..."}, a labeled `score: 0.85`, '
            f"or a bare number; got: {text!r}"
        )

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        stripped = text.strip()
        if stripped.startswith("```") and stripped.endswith("```") and len(stripped) >= 6:
            inner = stripped[3:-3]
            lang = _FENCE_LANG_RE.match(inner)
            if lang:
                inner = inner[lang.end() :]
            if "```" not in inner:
                return inner.strip()
        if stripped.startswith("```"):
            lines = stripped.splitlines()
            if len(lines) >= 2 and lines[0].lstrip().startswith("```"):
                body = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
                return "\n".join(body).strip()
        return stripped

    @classmethod
    def _strip_think_and_fences(cls, text: str, *, strip_think: bool = True) -> str:
        """Strip `<think>...</think>` reasoning blocks and surrounding Markdown code fences."""
        cleaned = text.strip()
        if strip_think:
            cleaned = _THINK_BLOCK_RE.sub("", cleaned)
            cleaned = _OPEN_THINK_TAIL_RE.sub("", cleaned).strip()
        cleaned = cls._strip_code_fence(cleaned)
        if strip_think:
            cleaned = _THINK_BLOCK_RE.sub("", cleaned)
            cleaned = _OPEN_THINK_TAIL_RE.sub("", cleaned).strip()
        return cleaned

    @staticmethod
    def _validate_score(score: float, *, source: str) -> float:
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(
                f"Judge {source} score must be finite and between 0.0 and 1.0; got {score!r}"
            )
        return score

    @staticmethod
    def _is_response_format_error(exc: Exception) -> bool:
        message = str(exc).lower()
        markers = (
            "response_format",
            "json_object",
            "structured output",
        )
        if any(marker in message for marker in markers):
            return True
        if ("unsupported parameter" in message or "invalid parameter" in message) and (
            "json" in message or "schema" in message
        ):
            return True
        return False

    @staticmethod
    def _is_temperature_error(exc: Exception) -> bool:
        message = str(exc).lower()
        if "temperature" not in message:
            return False
        markers = (
            "unsupported",
            "not supported",
            "only the default",
            "invalid",
            "cannot be set",
            "must be 1",
            "does not support",
        )
        return any(marker in message for marker in markers)

    @staticmethod
    def _is_length_truncated_empty(response: Any) -> bool:
        try:
            choices = response["choices"] if isinstance(response, dict) else response.choices
            if not choices:
                return False
            first = choices[0]
            finish_reason = (
                first.get("finish_reason")
                if isinstance(first, dict)
                else getattr(first, "finish_reason", None)
            )
            return str(finish_reason or "").strip().lower() == "length"
        except (KeyError, AttributeError, IndexError, TypeError):
            return False

    @staticmethod
    def _is_max_tokens_limit_error(exc: Exception) -> bool:
        message = str(exc).lower()
        if "max_tokens" not in message and "max_completion_tokens" not in message:
            return False
        markers = (
            "maximum",
            "exceed",
            "too large",
            "too high",
            "at most",
            "limit",
            "must be <=",
            "less than or equal",
            "cannot be greater",
        )
        return any(marker in message for marker in markers)
