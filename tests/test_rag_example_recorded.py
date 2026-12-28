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
    assert len(result.per_example) == 5
    aggregate = result.aggregate()
    assert aggregate["faithfulness"] == pytest.approx(0.8)
    assert aggregate["context_precision"] == pytest.approx(0.8)
    assert aggregate["answer_relevancy"] == pytest.approx(1.0)
    # Row 4 demonstrates a flagged contradiction; Row 5 demonstrates an honest abstention.
    by_input = {row["input"]: row for row in result.per_example}
    contradicted = by_input["What is the return window for clearance items?"]
    assert contradicted["scores"]["faithfulness"] == pytest.approx(0.0)
    assert contradicted["metadata"]["faithfulness_proof"]["claims"][0]["verdict"] == "CONTRADICTED"
    abstention = by_input["What is the customer support phone number?"]
    assert abstention["scores"]["faithfulness"] == pytest.approx(1.0)
    assert abstention["metadata"]["faithfulness_proof"]["claims"][0]["evidence_quote"] is None
    # Recorded payloads make no live judge calls, so there is no spend to report.
    assert result.judge_usage is None
    assert all("judge_usage" not in row["metadata"] for row in result.per_example)
