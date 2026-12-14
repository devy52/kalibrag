"""Historical evaluation run persistence and lookup store.

Purpose:
    Saves and loads serialized ``EvalResult`` snapshots in ``.kalibrag/runs`` for regression diffing.
Inputs / Outputs:
    Persists run metadata, summary scores, and per-example results as UTF-8 JSON files.
Architecture Fit:
    Storage component used by ``Runner`` (when ``save_run=True``) and ``kalibrag runs`` / ``diff``.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Optional

from kalibrag.core.runner import EvalResult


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

    def save(self, result: EvalResult, run_id: Optional[str] = None) -> str:
        run_id = run_id or generate_run_id()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.runs_dir / f"{run_id}.json"

        payload = {
            "run_id": run_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "track": result.config.track,
            "dataset": result.config.dataset,
            "adapter": result.config.adapter,
            "judge_backend": result.config.judge_backend,
            "judge_model": result.config.judge_model,
            "aggregate": result.aggregate(),
            "error_count": result.error_count,
            "error_rate": result.error_rate,
            "cache_stats": result.cache_stats,
            "judge_usage": result.judge_usage,
            "ensemble_agreement": result.ensemble_agreement,
            "per_example": result.per_example,
        }
        path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return run_id

    def _resolve_existing_path(self, run_id: str) -> Path:
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            available = self.list_runs()
            hint = f"Available runs: {', '.join(available)}" if available else "No runs stored yet."
            raise FileNotFoundError(f"No stored run '{run_id}' in {self.runs_dir}. {hint}")
        return path

    def load(self, run_id: str) -> dict[str, Any]:
        """Load a stored run snapshot by ``run_id``."""
        return json.loads(self._resolve_existing_path(run_id).read_text(encoding="utf-8"))

    def delete(self, run_id: str) -> None:
        """Delete a stored run snapshot by ``run_id``."""
        self._resolve_existing_path(run_id).unlink()

    def list_runs(self) -> list[str]:
        if not self.runs_dir.exists():
            return []
        return sorted(p.stem for p in self.runs_dir.glob("*.json"))
