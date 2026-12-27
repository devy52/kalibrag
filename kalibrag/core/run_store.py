"""Historical evaluation run persistence and lookup store.

Purpose:
    Saves and loads serialized ``EvalResult`` snapshots in ``.kalibrag/runs`` for regression diffing.
Inputs / Outputs:
    Persists versioned run metadata (``schema_version``), summary scores, and per-example results as UTF-8 JSON files.
Architecture Fit:
    Storage component used by ``Runner`` (when ``save_run=True``) and ``kalibrag runs`` / ``diff``.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from kalibrag.core.runner import EvalResult
from kalibrag.judges.litellm_judge import (
    DEFAULT_MAX_TOKENS,
    _is_sensitive_config_key,
    _redact_secret_value,
)

_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
RUN_STORE_SCHEMA_VERSION = "1.0"
LEGACY_RUN_STORE_SCHEMA_VERSION = "0.x-legacy"


def _is_sensitive_key(key: str) -> bool:
    """Return True if a config key likely holds a credential, token, cookie, or auth header."""
    return _is_sensitive_config_key(key)


def _redact_value(value: Any) -> Any:
    """Recursively drop sensitive dict keys and scrub URL userinfo / private keys."""
    return _redact_secret_value(value)


def _build_redacted_judge_config(result: EvalResult) -> dict[str, Any]:
    """Assemble sanitized effective judge settings for the RunStore header (`BF-008`)."""
    raw_jc = result.config.judge_config if isinstance(result.config.judge_config, dict) else {}
    sanitized: dict[str, Any] = _redact_value(raw_jc)
    if result.config.effective_backend in ("litellm", "ensemble"):
        sanitized.setdefault("temperature", 0.0)
        sanitized.setdefault("max_tokens", DEFAULT_MAX_TOKENS)
    sanitized.setdefault("faithfulness_mode", result.config.faithfulness_mode)
    ev_cfg = result.config.evaluator_config
    if isinstance(ev_cfg, dict):
        if "extraction_mode" in ev_cfg:
            sanitized.setdefault("extraction_mode", ev_cfg["extraction_mode"])
        elif isinstance(ev_cfg.get("rag"), dict) and "extraction_mode" in ev_cfg["rag"]:
            sanitized.setdefault("extraction_mode", ev_cfg["rag"]["extraction_mode"])
    return sanitized


def _validate_run_id(run_id: str) -> str:
    """Validate that a run_id is a safe single-segment filename stem."""
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("Invalid run_id: must be a non-empty string.")
    if run_id in (".", "..") or ".." in run_id or "/" in run_id or "\\" in run_id:
        raise ValueError(f"Invalid run_id {run_id!r}: path traversal and separators are not allowed.")
    if not _SAFE_RUN_ID_RE.fullmatch(run_id):
        raise ValueError(
            f"Invalid run_id {run_id!r}: only letters, digits, '.', '_', and '-' are allowed."
        )
    return run_id


def generate_run_id() -> str:
    """Timestamp + short random suffix — sorts naturally by time, stays
    unique even if two runs start in the same second."""
    ts = time.strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:6]
    return f"{ts}-{suffix}"


class RunStore:
    """Persists full run results as plain JSON files — one per run, human
    readable, no database. This is what makes `kalibrag diff` possible
    without needing the old config or system still available to re-run:
    compare against history instead of re-executing it.
    """

    def __init__(self, runs_dir: str = ".kalibrag/runs") -> None:
        self.runs_dir = Path(runs_dir)

    def _resolve_path(self, run_id: str) -> Path:
        safe_id = _validate_run_id(run_id)
        base = self.runs_dir.resolve()
        target = (base / f"{safe_id}.json").resolve()
        if target.parent != base:
            raise ValueError(f"Invalid run_id {run_id!r}: escapes runs directory.")
        return target

    def save(self, result: EvalResult, run_id: Optional[str] = None) -> str:
        run_id = _validate_run_id(run_id) if run_id is not None else generate_run_id()
        path = self._resolve_path(run_id)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

        config = result.config
        backend = config.effective_backend
        settings = _build_redacted_judge_config(result)
        model = config.judge_model
        if backend == "ensemble":
            members = config.effective_models
            if members:
                settings["models"] = list(members)
                model = ", ".join(members)
            settings.setdefault("aggregation", config.ensemble_aggregation)
        payload = {
            "schema_version": RUN_STORE_SCHEMA_VERSION,
            "run_id": run_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "track": result.config.track,
            "dataset": result.config.dataset,
            "adapter": result.config.adapter,
            "judge_backend": backend,
            "judge_model": model,
            "judge_config": settings,
            "aggregate": result.aggregate(),
            "error_count": result.error_count,
            "error_rate": result.error_rate,
            "cache_stats": result.cache_stats,
            "judge_usage": result.judge_usage,
            "judge_latency": getattr(result, "judge_latency", None),
            "repeat_summary": getattr(result, "repeat_summary", None),
            "ensemble_agreement": result.ensemble_agreement,
            "per_example": result.per_example,
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return run_id

    def _resolve_existing_path(self, run_id: str) -> Path:
        path = self._resolve_path(run_id)
        if not path.exists():
            available = self.list_runs()
            hint = f"Available runs: {', '.join(available)}" if available else "No runs stored yet."
            raise FileNotFoundError(f"No stored run '{run_id}' in {self.runs_dir}. {hint}")
        return path

    def load(self, run_id: str) -> dict[str, Any]:
        """Load and minimally validate a stored run snapshot by ``run_id``.

        Legacy ``v0.3.x``–``v0.5.0`` snapshots written before ``schema_version``
        existed receive ``"0.x-legacy"`` on read without rewriting files on disk.
        """
        data = json.loads(self._resolve_existing_path(run_id).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("per_example"), list):
            raise ValueError(
                f"Corrupt stored run '{run_id}': expected JSON object with 'per_example' list."
            )
        data.setdefault("schema_version", LEGACY_RUN_STORE_SCHEMA_VERSION)
        return data

    def delete(self, run_id: str) -> None:
        """Delete a stored run snapshot by ``run_id``."""
        self._resolve_existing_path(run_id).unlink()

    def list_runs(self) -> list[str]:
        if not self.runs_dir.exists():
            return []
        return sorted(p.stem for p in self.runs_dir.glob("*.json"))
