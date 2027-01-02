"""Targeted coverage tests for v0.8.0 Phase D (demo, context, stats, cli, api).

Purpose:
    Exercises uncovered error paths, edge cases, and helper branches in
    ``kalibrag.demo``, ``kalibrag.core.context``, ``kalibrag.core.stats``,
    ``kalibrag.cli``, and ``kalibrag.api`` using offline mocks and ``tmp_path``.
Inputs / Outputs:
    Pure local unit tests; zero network or LLM calls.
Architecture Fit:
    Offline regression suite pushing core and overall coverage past the
    ``v0.8.0`` exit gate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
from unittest.mock import patch

import pytest

from kalibrag import api
from kalibrag.cli import ConfigError, cmd_cache_clear, cmd_demo, cmd_runs_delete, main as cli_main
from kalibrag.core.cache import FileCache
from kalibrag.core.config import EvalConfig
from kalibrag.core.context import normalize_context
from kalibrag.core.stats import paired_bootstrap_test, pearson_r, spearman_rho
from kalibrag.demo import RecordedDemoJudge, materialize_demo_files, run_demo


# ---------------------------------------------------------------------------
# kalibrag.demo
# ---------------------------------------------------------------------------


def test_recorded_demo_judge_fixture_and_error_paths(tmp_path: Path) -> None:
    """Cover custom fixture_path, missing section, non-dict section, unknown prompt/question, scalar score."""
    missing = tmp_path / "missing.json"
    missing.write_text("{}", encoding="utf-8")
    with pytest.raises(KeyError, match="payload section"):
        RecordedDemoJudge(fixture_path=str(missing))

    bad_type = tmp_path / "bad_type.json"
    bad_type.write_text(json.dumps({"recorded_rag_example": []}), encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        RecordedDemoJudge(fixture_path=str(bad_type))

    valid_fixture = tmp_path / "valid.json"
    valid_fixture.write_text(
        json.dumps(
            {
                "recorded_rag_example": {
                    "faithfulness": {"known question": '{"score": 0.9}'},
                }
            }
        ),
        encoding="utf-8",
    )
    judge = RecordedDemoJudge(fixture_path=str(valid_fixture))
    with pytest.raises(ValueError, match="unrecognized prompt"):
        judge.score("Unrecognized prefix prompt")
    with pytest.raises(KeyError, match="No recorded"):
        judge.score("You are an expert fact-checking judge unknown")
    # Scalar JSON payload via score_with_proof falls back cleanly.
    val, proof = judge.score_with_proof("You are an expert fact-checking judge\nknown question")
    assert val == 0.9
    assert isinstance(proof, dict)


def test_demo_materialize_overwrite_and_keep(tmp_path: Path) -> None:
    """Cover materialize_demo_files FileExistsError, overwrite=True, and run_demo(keep=True)."""
    dest = tmp_path / "demo_out"
    cfg_path = materialize_demo_files(dest)
    assert cfg_path.is_file()
    with pytest.raises(FileExistsError, match="already exist"):
        materialize_demo_files(dest, overwrite=False)
    materialize_demo_files(dest, overwrite=True)

    _, res, report_path = run_demo(keep=True)
    assert res.error_count == 0
    assert report_path is not None and report_path.is_file()


def test_cmd_demo_and_runs_delete_and_cache_clear(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Cover cmd_demo, cmd_runs_delete error/success, and cmd_cache_clear CLI branches."""
    dest = tmp_path / "cli_demo"
    rc = cmd_demo(argparse.Namespace(dir=str(dest), keep=False, overwrite=False))
    assert rc == 0
    assert "KalibRAG Offline Demo" in capsys.readouterr().out

    with pytest.raises(ConfigError, match="already exist"):
        cmd_demo(argparse.Namespace(dir=str(dest), keep=False, overwrite=False))

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    with pytest.raises(ConfigError, match="No stored run"):
        cmd_runs_delete(argparse.Namespace(runs_dir=str(runs_dir), run_id="missing-id"))
    (runs_dir / "ok-run.json").write_text("{}", encoding="utf-8")
    assert cmd_runs_delete(argparse.Namespace(runs_dir=str(runs_dir), run_id="ok-run")) == 0
    assert not (runs_dir / "ok-run.json").exists()

    cache_dir = tmp_path / "cache"
    cache = FileCache(str(cache_dir))
    cache.set("k1", 1.0)
    assert cmd_cache_clear(argparse.Namespace(cache_dir=str(cache_dir))) == 0
    assert "Cleared 1 cached entry" in capsys.readouterr().out


def test_cli_main_version_and_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Cover cli_main --version and validate error path."""
    with patch.object(sys, "argv", ["kalibrag", "--version"]):
        with pytest.raises(SystemExit) as exc:
            cli_main()
        assert exc.value.code == 0
    assert "kalibrag" in capsys.readouterr().out

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("track: unknown_track\n", encoding="utf-8")
    with patch.object(sys, "argv", ["kalibrag", "validate", "--config", str(bad_cfg)]):
        with pytest.raises(SystemExit) as exc:
            cli_main()
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# kalibrag.core.context
# ---------------------------------------------------------------------------


def test_normalize_context_duck_documents_and_tolist() -> None:
    """Cover nested node objects, get_content(), tolist(), custom tuples, and empty sequences."""

    class _ArrayLike:
        def tolist(self) -> list[str]:
            return ["from_tolist"]

    class _EmptyArrayLike:
        def tolist(self) -> list[str]:
            return []

    class _ContentMethodDoc:
        metadata = {"source": "method.md"}

        def get_content(self) -> str:
            return "via get_content"

    class _InnerNode:
        text = "nested text"
        id_ = "n1"
        metadata = {"source": "inner.md"}

    class _WrapperNode:
        node = _InnerNode()
        score = 0.91

    texts, metas = normalize_context(_ArrayLike())
    assert texts == ["from_tolist"] and metas == [{}]

    texts_empty, metas_empty = normalize_context(_EmptyArrayLike())
    assert texts_empty == [] and metas_empty == []

    texts_m, metas_m = normalize_context([_ContentMethodDoc(), _WrapperNode()])
    assert texts_m == ["via get_content", "nested text"]
    assert metas_m[0]["source"] == "method.md"
    assert metas_m[1]["score"] == 0.91

    texts_gen, _ = normalize_context(x for x in ("g1", "g2"))
    assert texts_gen == ["g1", "g2"]
    texts_empty_gen, _ = normalize_context(x for x in ())
    assert texts_empty_gen == []
    assert normalize_context(12345) == (None, [])


# ---------------------------------------------------------------------------
# kalibrag.core.stats
# ---------------------------------------------------------------------------


def test_stats_validation_and_edge_cases() -> None:
    """Cover pearson_r, spearman_rho, and paired_bootstrap_test edge/error paths."""
    with pytest.raises(ValueError, match="Length mismatch"):
        pearson_r([1.0], [1.0, 2.0])
    assert pearson_r([1.0], [1.0]) is None
    assert pearson_r([2.0, 2.0, 2.0], [1.0, 2.0, 3.0]) is None

    with pytest.raises(ValueError, match="Length mismatch"):
        spearman_rho([1.0], [1.0, 2.0])
    assert spearman_rho([1.0], [2.0]) is None

    with pytest.raises(ValueError, match="Length mismatch"):
        paired_bootstrap_test([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="non-empty"):
        paired_bootstrap_test([], [])
    with pytest.raises(ValueError, match="Unsupported bootstrap"):
        paired_bootstrap_test([1.0, 0.0], [1.0, 0.0], metric="f1")
    with pytest.raises(ValueError, match="n_boot"):
        paired_bootstrap_test([1.0, 0.0], [1.0, 0.0], n_boot=0)
    with pytest.raises(ValueError, match="confidence"):
        paired_bootstrap_test([1.0, 0.0], [1.0, 0.0], confidence=1.0)
    with pytest.raises(ValueError, match="y_true is required"):
        paired_bootstrap_test([1.0, 0.0], [1.0, 0.0], metric="roc_auc")
    with pytest.raises(ValueError, match="Length mismatch"):
        paired_bootstrap_test([1.0, 0.0], [1.0, 0.0], y_true=[1], metric="roc_auc")

    res_auc = paired_bootstrap_test(
        [0.9, 0.8, 0.2, 0.1],
        [0.6, 0.7, 0.4, 0.3],
        y_true=[1, 1, 0, 0],
        metric="roc_auc",
        n_boot=20,
        seed=7,
    )
    assert res_auc["observed_a"] == 1.0
    assert res_auc["observed_b"] == 1.0
    assert res_auc["delta"] == 0.0

    # All-identical labels yield undefined AUC (None fields cleanly).
    res_undef = paired_bootstrap_test(
        [0.9, 0.8], [0.4, 0.3], y_true=[1, 1], metric="roc_auc", n_boot=10
    )
    assert res_undef["delta"] is None


# ---------------------------------------------------------------------------
# kalibrag.api
# ---------------------------------------------------------------------------


def test_api_compare_validation_and_fake_frameworks() -> None:
    """Cover compare() framework validation, missing precomputed_output, and fake harness paths."""
    rows = [{"id": "1", "input": "Q?", "context": ["fact"], "metadata": {"precomputed_output": "fact"}}]

    with pytest.raises(ValueError, match="faithfulness_mode"):
        api.compare(rows, frameworks=["zero_shot"], faithfulness_mode="invalid")

    with pytest.raises(ValueError, match="Unknown comparison framework"):
        api.compare(rows, frameworks=["nonexistent_fw"])

    with pytest.raises(ValueError, match="missing a precomputed output"):
        api.compare([{"id": "1", "input": "Q?", "context": ["fact"]}], frameworks=["zero_shot"])

    class _FakeZeroShot:
        def __init__(self, **_: Any) -> None:
            pass

        def evaluate_item(self, **_: Any) -> dict[str, Any]:
            return {"faithfulness": 1.0, "verdict": "SUPPORTED", "adapter_version": "fake"}

    with patch("kalibrag.evaluators.baseline_harnesses.ZeroShotFaithfulnessAdapter", _FakeZeroShot):
        res = api.compare(rows, frameworks=["zero_shot"], api_key="test-key")
    assert res.metrics["zero_shot"]["evaluated"] == 1
    assert res.records[0]["zero_shot"]["faithfulness"] == 1.0

    # _run_coro_sync inside a regular (no loop) context
    async def _simple() -> int:
        return 42

    assert api._run_coro_sync(_simple()) == 42

    # Non-OpenAI model without api_base triggers init_errors for deepeval/ragas/trulens cleanly
    with (
        patch("importlib.util.find_spec", return_value=object()),
        patch("kalibrag.evaluators.baseline_harnesses.ZeroShotFaithfulnessAdapter", _FakeZeroShot),
    ):
        cmp_err = api.compare(
            rows,
            frameworks=["zero_shot", "deepeval", "ragas", "trulens"],
            judge_model="anthropic/claude-3-5-sonnet",
            api_base=None,
            api_key="test-key",
        )
    assert cmp_err.metrics["zero_shot"]["evaluated"] == 1
    cfg_smoke = EvalConfig(track="text_similarity", dataset=rows, adapter="static", metrics=["exact_match"])
    assert cfg_smoke.track == "text_similarity"
