"""End-to-end workflow verification for KalibRAG (`kalibrag`).

Exercises the complete user workflow requested in package release audits:
1. Dataset loading (`.jsonl` with RAG, GraphRAG, retrieval, and reference fields)
2. Custom `BaseAdapter` returning `AdapterResponse` with dynamic runtime context
3. `LiteLLMJudge` with simulated Tier-1 strict JSON, Tier-2 regex salvage on truncated reasoning output, and timeout retry recovery
4. Multi-track evaluation (`rag`, `graph`, `retrieval`)
5. Run persistence (`RunStore`), listing (`kalibrag runs list`), and historical regression diffing (`kalibrag diff`)
6. Report generation across all 3 built-in reporters (`markdown`, `html`, `json`)
7. High-level programmatic SDK (`kalibrag.evaluate`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

import kalibrag
from kalibrag.cli import main as cli_main
from kalibrag.contracts.adapter import AdapterResponse, BaseAdapter
from kalibrag.contracts.judge_backend import BaseJudgeBackend
from kalibrag.core.config import EvalConfig
from kalibrag.core.registry import registry
from kalibrag.core.runner import Runner
from kalibrag.judges.litellm_judge import LiteLLMJudge


class SimulatedEnterpriseGraphAdapter(BaseAdapter):
    """Simulates a live hybrid Vector + GraphRAG enterprise system."""

    def __init__(self, degrade_second_example: bool = False) -> None:
        self.degrade_second_example = degrade_second_example

    def run(self, example_input: str, metadata: dict[str, Any] | None = None) -> AdapterResponse:
        if "Acquisition" in example_input:
            if self.degrade_second_example:
                return AdapterResponse(
                    output="Acme Corp acquired BetaTech in 2029 for $99B without regulatory approval.",
                    context=[
                        "[graph] (Acme Corp)-[ACQUIRED {year: 2024}]->(BetaTech)",
                        "Acme Corp completed the acquisition of BetaTech in Q2 2024 for $1.2B.",
                    ],
                    metadata={"route_taken": "both"},
                )
            return AdapterResponse(
                output="Acme Corp acquired BetaTech in 2024 for $1.2B [chunk_1].",
                context=[
                    "[graph] (Acme Corp)-[ACQUIRED {year: 2024}]->(BetaTech)",
                    "Acme Corp completed the acquisition of BetaTech in Q2 2024 for $1.2B.",
                ],
                metadata={"route_taken": "both"},
            )
        return AdapterResponse(
            output="Refunds are accepted within 30 days of purchase with a valid receipt.",
            context=[
                "Policy 4.1: Refunds are accepted within 30 days of purchase with a valid receipt.",
                "[graph] (RefundPolicy)-[WINDOW_DAYS]->(30)",
            ],
            metadata={"route_taken": "vector"},
        )


class SalvageSimulatingJudge(BaseJudgeBackend):
    """Uses `LiteLLMJudge._parse_proof_payload` parsing & calibration pipeline on realistic LLM responses,
    including a truncated `<think>` output that triggers Tier-2 regex salvage.
    """

    def __init__(self, model: str = "mock-judge", **kwargs: Any) -> None:
        self.model = model
        self._parser = LiteLLMJudge(model=model, faithfulness_mode="strict")

    def score(self, prompt: str) -> float:
        sc, _ = self.score_with_proof(prompt)
        return float(sc)

    def score_with_proof(self, prompt: str) -> tuple[float, dict[str, Any]]:
        # Simulate a truncated reasoning response on the hallucinated 2029 output to exercise Tier-2 salvage
        if "2029" in prompt:
            raw_truncated = (
                "<think>Checking claims against graph context... The year 2029 and $99B contradict 2024 and $1.2B.</think>\n"
                '{"total_claims": 2, "supported_claims": 0, "ungrounded_claims": 1, '
                '"contradicted_claims": 1, "claim_support_ratio": 0.0, "score": 0.0, '
                '"reason": "Contradicts acquisition year and price'  # intentionally truncated JSON
            )
            return self._parser._parse_proof_payload(
                raw_truncated, mode="strict", hallucination_penalty=0.5
            )

        raw_valid = json.dumps(
            {
                "total_claims": 2,
                "supported_claims": 2,
                "ungrounded_claims": 0,
                "contradicted_claims": 0,
                "claim_support_ratio": 1.0,
                "score": 1.0,
                "reason": "All claims grounded in retrieved policy and graph edges.",
            }
        )
        return self._parser._parse_proof_payload(
            raw_valid, mode="strict", hallucination_penalty=0.5
        )


def _invoke_cli(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> int:
    monkeypatch.setattr(sys, "argv", ["kalibrag", *argv])
    with pytest.raises(SystemExit) as exc_info:
        cli_main()
    return int(exc_info.value.code or 0)


def _write_e2e_dataset(path: Path) -> Path:
    rows = [
        {
            "input": "What is the refund policy window?",
            "reference": "Refunds are accepted within 30 days of purchase with a valid receipt.",
            "context": [
                "Policy 4.1: Refunds are accepted within 30 days of purchase with a valid receipt.",
                "[graph] (RefundPolicy)-[WINDOW_DAYS]->(30)",
            ],
            "metadata": {
                "relevant_chunks": [
                    "Policy 4.1: Refunds are accepted within 30 days of purchase with a valid receipt."
                ],
                "answerable": True,
                "gold_entities": ["Refunds", "30 days"],
                "precomputed_output": "Refunds are accepted within 30 days of purchase with a valid receipt.",
            },
        },
        {
            "input": "When did Acme Corp complete the Acquisition of BetaTech?",
            "reference": "Acme Corp acquired BetaTech in 2024 for $1.2B.",
            "context": [
                "[graph] (Acme Corp)-[ACQUIRED {year: 2024}]->(BetaTech)",
                "Acme Corp completed the acquisition of BetaTech in Q2 2024 for $1.2B.",
            ],
            "metadata": {
                "relevant_chunks": [
                    "Acme Corp completed the acquisition of BetaTech in Q2 2024 for $1.2B."
                ],
                "answerable": True,
                "gold_entities": ["Acme Corp", "BetaTech", "2024"],
                "precomputed_output": "Acme Corp acquired BetaTech in 2024 for $1.2B.",
            },
        },
    ]
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return path


def test_full_cli_and_storage_e2e_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercises CLI `run`, `runs list`, `diff`, `assert`, `compare`, and all 3 report formats (`md`, `html`, `json`)."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent))
    dataset_path = _write_e2e_dataset(tmp_path / "enterprise_e2e.jsonl")
    runs_dir = tmp_path / "runs"
    cache_dir = tmp_path / "cache"

    md_report = tmp_path / "report_baseline.md"
    html_report = tmp_path / "report_candidate.html"
    json_report = tmp_path / "report_candidate.json"

    cfg_baseline = tmp_path / "baseline.yaml"
    cfg_baseline.write_text(
        "\n".join(
            [
                "track: [rag, graph, retrieval]",
                f"dataset: {dataset_path.as_posix()}",
                "adapter: tests.test_e2e_workflow:SimulatedEnterpriseGraphAdapter",
                "adapter_config:",
                "  degrade_second_example: false",
                "judge_backend: tests.test_e2e_workflow:SalvageSimulatingJudge",
                "judge_model: mock-judge",
                "reporter: markdown",
                f"output: {md_report.as_posix()}",
                f"runs_dir: {runs_dir.as_posix()}",
                f"cache_dir: {cache_dir.as_posix()}",
                "thresholds:",
                "  - metric: rag.faithfulness",
                "    min: 0.90",
            ]
        ),
        encoding="utf-8",
    )

    cfg_candidate = tmp_path / "candidate.yaml"
    cfg_candidate.write_text(
        "\n".join(
            [
                "track: [rag, graph, retrieval]",
                f"dataset: {dataset_path.as_posix()}",
                "adapter: tests.test_e2e_workflow:SimulatedEnterpriseGraphAdapter",
                "adapter_config:",
                "  degrade_second_example: true",
                "judge_backend: tests.test_e2e_workflow:SalvageSimulatingJudge",
                "judge_model: mock-judge",
                "reporter: html",
                f"output: {html_report.as_posix()}",
                f"runs_dir: {runs_dir.as_posix()}",
                "cache: false",
                "thresholds:",
                "  - metric: rag.faithfulness",
                "    min: 0.90",
            ]
        ),
        encoding="utf-8",
    )

    # 1. Run baseline via CLI and verify exit code 0 + markdown report + saved run
    rc_base = _invoke_cli(monkeypatch, ["run", "--config", str(cfg_baseline), "--run-id", "run_baseline"])
    assert rc_base == 0
    assert md_report.exists()
    md_text = md_report.read_text(encoding="utf-8")
    assert "rag.faithfulness" in md_text
    assert "graph.graph_utilization_rate" in md_text
    assert "retrieval.precision_at_k" in md_text

    # 2. Assert threshold gate passes on baseline (faithfulness = 1.0 >= 0.90)
    rc_assert_pass = _invoke_cli(monkeypatch, ["assert", "--config", str(cfg_baseline)])
    assert rc_assert_pass == 0

    # 3. Run degraded candidate (triggers Tier-2 truncated JSON salvage on item 2 -> faithfulness drops to 0.50)
    rc_cand = _invoke_cli(monkeypatch, ["run", "--config", str(cfg_candidate), "--run-id", "run_candidate"])
    assert rc_cand == 0
    assert html_report.exists()
    assert "<html" in html_report.read_text(encoding="utf-8").lower()

    # 4. Assert threshold gate fails with exit code 1 on degraded candidate (mean faithfulness = 0.50 < 0.90)
    rc_assert_fail = _invoke_cli(monkeypatch, ["assert", "--config", str(cfg_candidate)])
    assert rc_assert_fail == 1

    # 5. Verify JSON reporter output and salvaged score accuracy
    cfg_json = EvalConfig.from_yaml(str(cfg_candidate))
    cfg_json.reporter = "json"
    cfg_json.output = str(json_report)
    res_json = Runner(cfg_json).run()
    registry.resolve_reporter("json")().render(res_json.per_example, str(json_report))
    parsed_json_report = json.loads(json_report.read_text(encoding="utf-8"))
    rows_json = parsed_json_report["per_example"] if isinstance(parsed_json_report, dict) and "per_example" in parsed_json_report else parsed_json_report
    assert len(rows_json) == 2
    assert res_json.per_example[0]["scores"]["rag.faithfulness"] == 1.0
    assert res_json.per_example[1]["scores"]["rag.faithfulness"] == 0.0

    # 6. List runs and diff baseline vs candidate via CLI
    rc_list = _invoke_cli(monkeypatch, ["runs", "list", "--runs-dir", str(runs_dir)])
    assert rc_list == 0

    rc_diff = _invoke_cli(
        monkeypatch,
        [
            "diff",
            "run_baseline",
            "run_candidate",
            "--runs-dir",
            str(runs_dir),
            "--regression-threshold",
            "0.05",
        ],
    )
    assert rc_diff == 0

    # 7. Live compare command
    rc_compare = _invoke_cli(
        monkeypatch,
        [
            "compare",
            "--config-a",
            str(cfg_baseline),
            "--config-b",
            str(cfg_candidate),
        ],
    )
    assert rc_compare == 0


def test_sdk_evaluate_and_judge_timeout_recovery(tmp_path: Path) -> None:
    """Verifies programmatic `kalibrag.evaluate` and ensures `LiteLLMJudge` recovers
    gracefully when an upstream API call times out or returns truncated JSON.
    """
    dataset_path = _write_e2e_dataset(tmp_path / "sdk_data.jsonl")

    # 1. Programmatic `kalibrag.evaluate()` across multiple tracks
    eval_res = kalibrag.evaluate(
        data=str(dataset_path),
        track=["rag", "graph", "retrieval"],
        judge_backend="dummy",
        judge_model="dummy",
    )
    summary_str = eval_res.summary()
    assert "KALIBRAG EVALUATION SUMMARY" in summary_str
    assert "rag.faithfulness" in eval_res.scores
    assert "graph.entity_relation_coverage" in eval_res.scores

    # 2. Programmatic `LiteLLMJudge` resilience under transient timeout followed by truncated JSON salvage
    try:
        import litellm as litellm_mod  # type: ignore[import-not-found]
    except ImportError:
        class _SimTimeout(Exception):
            def __init__(self, message: str = "", model: str = "", llm_provider: str = "") -> None:
                super().__init__(message)

        litellm_mod = SimpleNamespace(
            completion=MagicMock(),
            suppress_debug_info=True,
            exceptions=SimpleNamespace(Timeout=_SimTimeout),
        )

    judge = LiteLLMJudge(model="gpt-oss-20b", max_retries=2, faithfulness_mode="strict")
    mock_Resp = {
        "choices": [
            {
                "message": {
                    "content": (
                        "<think>Analyzing claims...</think>"
                        '{"claims": [{"claim": "Refunds are accepted within 30 days.", "verdict": "SUPPORTED", "evidence": "Policy 4.1"}, '
                        '{"claim": "Truncated second claim'
                    )
                }
            }
        ]
    }

    timeout_err = litellm_mod.exceptions.Timeout(
        message="Simulated API timeout", model="gpt-oss-20b", llm_provider="openai"
    )
    with patch.dict("sys.modules", {"litellm": litellm_mod}):
        with patch.object(litellm_mod, "completion", side_effect=[timeout_err, mock_Resp]), patch("time.sleep"):
            score, proof = judge.score_with_proof("Verify faithfulness of claims.")

    assert score == 1.0
    assert proof.get("salvaged_from_truncated_json") is True
