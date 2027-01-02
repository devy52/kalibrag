"""Thread-safe atomic disk cache for judge scoring responses.

Purpose:
    Caches ``score`` and ``score_with_proof`` results keyed by schema version, model, config fingerprint, and prompt hash.
Inputs / Outputs:
    Wraps a ``BaseJudgeBackend``; reads/writes versioned JSON files in ``.kalibrag/cache``.
Architecture Fit:
    Decorator layer around judge backends invoked by ``Runner``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from kalibrag.contracts.judge_backend import BaseJudgeBackend

# Increment whenever judge prompt/parser/calibration semantics change so old
# cached payloads cannot bleed stale scores across library versions.
CACHE_SCHEMA_VERSION = "v3"


class FileCache:
    """Simple, inspectable file-based cache — one JSON file per entry under
    a cache directory. Writes atomically via a sibling temp file + os.replace()
    so concurrent writers never corrupt partially written entries.
    """

    def __init__(self, cache_dir: str = ".kalibrag/cache", store_prompts: bool = False) -> None:
        self.cache_dir = Path(cache_dir)
        self.store_prompts = bool(store_prompts)
        self._write_lock = threading.Lock()

    def _path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get_entry(self, key: str) -> Optional[dict]:
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
            return None
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            return None

    def get(self, key: str) -> Optional[float]:
        entry = self.get_entry(key)
        if entry is None or "score" not in entry:
            return None
        try:
            return float(entry["score"])
        except (TypeError, ValueError):
            return None

    def set(self, key: str, score: float, metadata: Optional[dict] = None) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self._path_for(key)
        extra_meta = dict(metadata or {})
        if "prompt" in extra_meta and "prompt_sha256" not in extra_meta:
            extra_meta["prompt_sha256"] = hashlib.sha256(
                str(extra_meta["prompt"]).encode("utf-8")
            ).hexdigest()
        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "score": score,
            "cached_at": time.time(),
            "cached_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **extra_meta,
        }
        serialized = json.dumps(payload, indent=2)
        with self._write_lock:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=self.cache_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(serialized)
                for attempt in range(5):
                    try:
                        os.replace(tmp_name, path)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.005 * (attempt + 1))
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

    def clear(self) -> int:
        if not self.cache_dir.exists():
            return 0
        count = 0
        for f in self.cache_dir.glob("*.json"):
            f.unlink()
            count += 1
        return count


def cache_key(
    judge_backend_name: str,
    judge_model: str,
    prompt: str,
    fingerprint: Optional[dict[str, Any]] = None,
    call_kind: str = "proof",
) -> str:
    """The prompt already fully encodes the evaluator's template plus the
    example's input/output/context — so (schema_version, call_kind, backend, model,
    prompt) plus any non-empty backend configuration fingerprint is a complete,
    sufficient cache key."""
    version_tag = (
        CACHE_SCHEMA_VERSION
        if call_kind == "proof"
        else f"{CACHE_SCHEMA_VERSION}:{call_kind}"
    )
    canonical = json.dumps(
        [version_tag, judge_backend_name, judge_model, prompt, fingerprint or {}],
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class CachingJudgeBackend(BaseJudgeBackend):
    """Wraps any BaseJudgeBackend with a transparent cache: same schema version,
    backend, model, and prompt -> same score, no repeat API call. Stores
    `prompt_sha256` by default so sensitive enterprise prompts are not persisted
    in plaintext unless `store_prompts=True`.

    Note: this only helps judge-backend-based evaluators (rag, generic).
    The ragas track manages its own LLM calls internally, bypassing
    judge_backend entirely, so caching doesn't apply there.
    """

    def __init__(
        self,
        inner: BaseJudgeBackend,
        cache: FileCache,
        model: str = "",
        store_prompts: Optional[bool] = None,
    ) -> None:
        self.inner = inner
        self.cache = cache
        self.model = model or getattr(inner, "model", "")
        self.store_prompts = (
            bool(store_prompts)
            if store_prompts is not None
            else bool(getattr(cache, "store_prompts", False))
        )
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()  # hits/misses may be incremented from multiple worker threads

    def _build_metadata(self, prompt: str, proof: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "judge_backend": type(self.inner).__name__,
            "judge_model": self.model,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        }
        if self.store_prompts:
            meta["prompt"] = prompt
        if proof is not None:
            meta["proof"] = proof
        return meta

    def _key_for(self, prompt: str, call_kind: str = "proof") -> str:
        fp = getattr(self.inner, "cache_fingerprint", None)
        if not isinstance(fp, dict) or not fp:
            fp = None
        return cache_key(
            type(self.inner).__name__,
            self.model,
            prompt,
            fingerprint=fp,
            call_kind=call_kind,
        )

    def _replay_inner_proof(self, proof: dict[str, Any]) -> None:
        replay = getattr(self.inner, "record_cached_proof", None)
        if callable(replay):
            replay(proof)

    def score(self, prompt: str) -> float:
        key = self._key_for(prompt, call_kind="score")
        cached = self.cache.get(key)
        if cached is not None:
            with self._lock:
                self.hits += 1
            return cached

        with self._lock:
            self.misses += 1
        result = self.inner.score(prompt)
        self.cache.set(key, result, metadata=self._build_metadata(prompt))
        return result

    @staticmethod
    def _valid_cached_proof_score(entry: Optional[dict[str, Any]]) -> Optional[float]:
        if entry is None or "proof" not in entry or not isinstance(entry["proof"], dict):
            return None
        if "score" not in entry or isinstance(entry["score"], bool):
            return None
        try:
            score_val = float(entry["score"])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score_val):
            return None
        return score_val

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        key = self._key_for(prompt, call_kind="proof")
        entry = self.cache.get_entry(key)
        cached_score = self._valid_cached_proof_score(entry)
        if entry is not None and cached_score is not None:
            with self._lock:
                self.hits += 1
            self._replay_inner_proof(entry["proof"])
            return cached_score, entry["proof"]

        with self._lock:
            self.misses += 1
        score, proof = self.inner.score_with_proof(prompt)
        self.cache.set(key, score, metadata=self._build_metadata(prompt, proof=proof))
        return score, proof

    async def ascore(self, prompt: str) -> float:
        key = self._key_for(prompt, call_kind="score")
        cached = self.cache.get(key)
        if cached is not None:
            with self._lock:
                self.hits += 1
            return cached

        with self._lock:
            self.misses += 1
        result = await self.inner.ascore(prompt)
        self.cache.set(key, result, metadata=self._build_metadata(prompt))
        return result

    async def ascore_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        key = self._key_for(prompt, call_kind="proof")
        entry = self.cache.get_entry(key)
        cached_score = self._valid_cached_proof_score(entry)
        if entry is not None and cached_score is not None:
            with self._lock:
                self.hits += 1
            self._replay_inner_proof(entry["proof"])
            return cached_score, entry["proof"]

        with self._lock:
            self.misses += 1
        score, proof = await self.inner.ascore_with_proof(prompt)
        self.cache.set(key, score, metadata=self._build_metadata(prompt, proof=proof))
        return score, proof

