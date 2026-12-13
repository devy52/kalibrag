"""The zero-key RAG quickstart must run end to end from recorded payloads."""

from __future__ import annotations

from pathlib import Path

import pytest

from kalibrag.core.config import EvalConfig
from kalibrag.core.runner import Runner

_CONFIG = Path(__file__).resolve().parents[1] / "examples" / "rag_example" / "config.yaml"


def test_rag_example_runs_offline_with_recorded_judge(tmp_path) -> None:
    config = EvalConfig.from_yaml(str(_CONFIG)).model_copy(
        update={
            "cache": False,
            "save_run": False,
            "output": str(tmp_path / "report.md"),
        }
    )
    result = Runner(config).run()

    assert config.judge_backend == "recorded_judge:RecordedJudge"
    assert result.error_count == 0
    aggregate = result.aggregate()
    assert aggregate["faithfulness"] == pytest.approx(1.0)
    assert aggregate["context_precision"] == pytest.approx(1.0)
    assert aggregate["answer_relevancy"] == pytest.approx(1.0)
    # Recorded payloads make no live judge calls, so there is no spend to report.
    assert result.judge_usage is None
    assert all("judge_usage" not in row["metadata"] for row in result.per_example)
