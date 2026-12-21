"""Test provider selection and dataset checks without making live requests."""

import runpy
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def live_main(monkeypatch):
    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    script = Path(__file__).resolve().parents[1] / "examples" / "fireworks_eval.py"
    main = runpy.run_path(str(script))["main"]
    monkeypatch.setitem(
        main.__globals__, "dotenv_values", Mock(side_effect=AssertionError)
    )
    return main


def test_local_model_uses_only_loopback_without_optional_ragas(live_main, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval", "--live", "--local", "--mode", "decoupled", "--suite", "evidence"],
    )
    monkeypatch.setenv("FIREWORKS_API_KEY", "unused-test-value")
    monkeypatch.setitem(
        live_main.__globals__, "version", Mock(side_effect=PackageNotFoundError)
    )
    evaluate = Mock(side_effect=RuntimeError("stop before inference"))
    monkeypatch.setattr("kalibrag.evaluate", evaluate)
    with pytest.raises(RuntimeError, match="stop before inference"):
        live_main()
    params = evaluate.call_args.kwargs
    assert params["judge_model"] == "openai/qwen3-4b"
    assert params["judge_config"]["api_base"] == "http://127.0.0.1:18085/v1"
    assert params["judge_config"]["api_key"] == "local"
    assert params["no_cache"] is True


def test_live_calls_require_opt_in(live_main, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval", "--suite", "evidence"])
    with pytest.raises(SystemExit) as exc:
        live_main()
    assert exc.value.code == 2


def test_halueval_rejects_other_files_before_inference(
    live_main, tmp_path, monkeypatch
):
    path = tmp_path / "unknown.parquet"
    path.write_bytes(b"unrelated data")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval",
            "--live",
            "--local",
            "--mode",
            "single_pass",
            "--suite",
            "halueval",
            "--parquet",
            str(path),
        ],
    )
    with pytest.raises(ValueError, match="pinned public HaluEval"):
        live_main()
