from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

import kalibrag.cli as cli_mod


@pytest.fixture()
def rag_project(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "input": "When was it built?",
                "context": ["It was built in 1889."],
                "metadata": {"precomputed_output": "It was built in 1889."},
            }
        )
        + "\n"
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        textwrap.dedent(
            f"""
            track: rag
            dataset: {dataset}
            adapter: static
            metrics: [faithfulness]
            judge_backend: dummy
            judge_model: dummy
            reporter: json
            output: {tmp_path / "report.json"}
            """
        )
    )
    return tmp_path, config


def _run_cli(*args: str) -> SimpleNamespace:
    """Invoke `kalibrag.cli.main()` in-process with captured stdio and exit code."""
    out = io.StringIO()
    err = io.StringIO()
    old_argv = sys.argv
    sys.argv = ["kalibrag", *args]
    returncode = 0
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                cli_mod.main()
            except SystemExit as exc:
                code = exc.code
                if code is None:
                    returncode = 0
                elif isinstance(code, int):
                    returncode = code
                else:
                    returncode = 1
    finally:
        sys.argv = old_argv
    return SimpleNamespace(returncode=returncode, stdout=out.getvalue(), stderr=err.getvalue())


def _run_cli_subprocess(*args: str) -> subprocess.CompletedProcess[str]:
    """Invoke `python -m kalibrag.cli` in a separate OS process for boundary tests."""
    return subprocess.run(
        [sys.executable, "-m", "kalibrag.cli", *args],
        capture_output=True,
        text=True,
    )


def test_cli_run_writes_report(rag_project):
    tmp_path, config = rag_project
    result = _run_cli("run", "--config", str(config))
    assert result.returncode == 0, result.stderr
    assert "faithfulness" in result.stdout
    assert (tmp_path / "report.json").exists()


def test_cli_assert_passes_when_threshold_met(rag_project):
    tmp_path, config = rag_project
    config.write_text(config.read_text() + "thresholds:\n  - metric: faithfulness\n    min: 0.0\n")
    result = _run_cli("assert", "--config", str(config))
    assert result.returncode == 0, result.stderr
    assert "passed" in result.stdout.lower()


def test_cli_assert_fails_when_threshold_not_met(rag_project):
    tmp_path, config = rag_project
    config.write_text(config.read_text() + "thresholds:\n  - metric: faithfulness\n    min: 1.1\n")
    result = _run_cli("assert", "--config", str(config))
    assert result.returncode == 1
    assert "failed" in result.stdout.lower()


def test_cli_run_with_missing_config_fails_cleanly(tmp_path):
    result = _run_cli("run", "--config", str(tmp_path / "nonexistent.yaml"))
    assert result.returncode == 2
    assert "Config error:" in result.stderr


def test_cli_run_with_missing_dataset_fails_with_execution_error(rag_project):
    tmp_path, config = rag_project
    config.write_text(config.read_text().replace("data.jsonl", "missing.jsonl"))
    result = _run_cli("run", "--config", str(config))
    assert result.returncode == 3
    assert "Execution error:" in result.stderr


def test_cli_compare(rag_project):
    tmp_path, config_a = rag_project
    config_b = tmp_path / "config_b.yaml"
    config_b.write_text(config_a.read_text().replace("report.json", "report_b.json"))
    result = _run_cli("compare", "--config-a", str(config_a), "--config-b", str(config_b))
    assert result.returncode == 0, result.stderr
    assert "faithfulness" in result.stdout
    assert "diff" in result.stdout


def test_cli_run_shows_cache_stats_by_default(rag_project):
    tmp_path, config = rag_project
    result = _run_cli("run", "--config", str(config))
    assert result.returncode == 0, result.stderr
    assert "Cache:" in result.stdout
    assert (tmp_path / ".kalibrag" / "cache").exists()


def test_cli_run_no_cache_flag_skips_cache_entirely(rag_project):
    tmp_path, config = rag_project
    result = _run_cli("run", "--config", str(config), "--no-cache")
    assert result.returncode == 0, result.stderr
    assert "Cache:" not in result.stdout
    assert not (tmp_path / ".kalibrag" / "cache").exists()


def test_cli_run_second_invocation_hits_cache(rag_project):
    """In-process CLI write followed by a fresh CLI subprocess read ->
    the subprocess must report a cache hit, proving cache persistence across
    OS process boundaries."""
    tmp_path, config = rag_project
    first = _run_cli("run", "--config", str(config))
    assert first.returncode == 0, first.stderr
    result = _run_cli_subprocess("run", "--config", str(config))
    assert result.returncode == 0, result.stderr
    assert "1 hit" in result.stdout


def test_cli_concurrency_flag_accepted(rag_project):
    tmp_path, config = rag_project
    result = _run_cli("run", "--config", str(config), "--concurrency", "4")
    assert result.returncode == 0, result.stderr
    assert "faithfulness" in result.stdout


def test_cli_cache_clear(rag_project):
    tmp_path, config = rag_project
    _run_cli("run", "--config", str(config))  # populate cache
    cache_dir = tmp_path / ".kalibrag" / "cache"
    assert list(cache_dir.glob("*.json"))

    result = _run_cli("cache", "clear", "--cache-dir", str(cache_dir))
    assert result.returncode == 0, result.stderr
    assert "Cleared" in result.stdout
    assert not list(cache_dir.glob("*.json"))


def test_cli_cache_clear_on_empty_dir(tmp_path):
    result = _run_cli("cache", "clear", "--cache-dir", str(tmp_path / "nonexistent"))
    assert result.returncode == 0, result.stderr
    assert "Cleared 0" in result.stdout


# -- Run store / diff --------------------------------------------------------


def test_cli_run_does_not_save_run_by_default(rag_project):
    tmp_path, config = rag_project
    result = _run_cli("run", "--config", str(config))
    assert result.returncode == 0, result.stderr
    assert "Run saved as:" not in result.stdout
    assert not (tmp_path / ".kalibrag" / "runs").exists()


def test_cli_run_save_run_flag_persists_run(rag_project):
    tmp_path, config = rag_project
    result = _run_cli("run", "--config", str(config), "--save-run")
    assert result.returncode == 0, result.stderr
    assert "Run saved as:" in result.stdout
    assert list((tmp_path / ".kalibrag" / "runs").glob("*.json"))


def test_cli_run_no_save_run_flag_skips_saving(rag_project):
    tmp_path, config = rag_project
    config.write_text(config.read_text() + "save_run: true\n")
    result = _run_cli("run", "--config", str(config), "--no-save-run")
    assert result.returncode == 0, result.stderr
    assert "Run saved as:" not in result.stdout
    assert not (tmp_path / ".kalibrag" / "runs").exists()


def test_cli_run_rejects_conflicting_save_run_flags(rag_project):
    _, config = rag_project
    both = _run_cli("run", "--config", str(config), "--save-run", "--no-save-run")
    assert both.returncode == 2
    assert "Config error:" in both.stderr

    iso = _run_cli("run", "--config", str(config), "--save-run", "--isolated")
    assert iso.returncode == 2
    assert "Config error:" in iso.stderr

    run_id_conflict = _run_cli("run", "--config", str(config), "--run-id", "x", "--no-save-run")
    assert run_id_conflict.returncode == 2
    assert "Config error:" in run_id_conflict.stderr


def test_cli_run_with_explicit_run_id(rag_project):
    tmp_path, config = rag_project
    result = _run_cli("run", "--config", str(config), "--run-id", "my-baseline")
    assert result.returncode == 0, result.stderr
    assert "my-baseline" in result.stdout
    assert (tmp_path / ".kalibrag" / "runs" / "my-baseline.json").exists()


def test_cli_runs_list(rag_project):
    tmp_path, config = rag_project
    _run_cli("run", "--config", str(config), "--run-id", "run-one")
    _run_cli("run", "--config", str(config), "--run-id", "run-two")

    result = _run_cli("runs", "list", "--runs-dir", str(tmp_path / ".kalibrag" / "runs"))
    assert result.returncode == 0, result.stderr
    assert "run-one" in result.stdout
    assert "run-two" in result.stdout


def test_cli_runs_list_empty(tmp_path):
    result = _run_cli("runs", "list", "--runs-dir", str(tmp_path / "nonexistent"))
    assert result.returncode == 0, result.stderr
    assert "No runs stored" in result.stdout


def test_cli_diff_two_saved_runs(rag_project):
    tmp_path, config = rag_project
    _run_cli("run", "--config", str(config), "--run-id", "baseline")
    _run_cli("run", "--config", str(config), "--run-id", "candidate")

    runs_dir = str(tmp_path / ".kalibrag" / "runs")
    result = _run_cli("diff", "baseline", "candidate", "--runs-dir", runs_dir)
    assert result.returncode == 0, result.stderr
    assert "faithfulness" in result.stdout
    # identical config run twice -> identical scores -> no regressions
    assert "No per-example regressions found." in result.stdout


def test_cli_diff_missing_run_fails_with_clear_message(tmp_path):
    result = _run_cli("diff", "nonexistent-a", "nonexistent-b", "--runs-dir", str(tmp_path / ".kalibrag" / "runs"))
    assert result.returncode != 0


def test_cli_compare_shows_no_regressions_for_identical_runs(rag_project):
    tmp_path, config_a = rag_project
    config_b = tmp_path / "config_b.yaml"
    config_b.write_text(config_a.read_text().replace("report.json", "report_b.json"))
    result = _run_cli("compare", "--config-a", str(config_a), "--config-b", str(config_b))
    assert result.returncode == 0, result.stderr
    assert "No per-example regressions found." in result.stdout


def test_importing_kalibrag_does_not_load_dotenv_but_cli_does(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("KALIBRAG_TEST_DOTENV_PROBE=loaded_from_env\n", encoding="utf-8")
    monkeypatch.delenv("KALIBRAG_TEST_DOTENV_PROBE", raising=False)

    lib_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, kalibrag; print(os.environ.get('KALIBRAG_TEST_DOTENV_PROBE', 'ABSENT'))",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert lib_proc.returncode == 0, lib_proc.stderr
    assert lib_proc.stdout.strip() == "ABSENT"

    cli_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import os, sys, kalibrag.cli as c; sys.argv=['kalibrag','cache','clear','--cache-dir','none'];\n"
            "try:\n c.main()\nexcept SystemExit:\n pass\nprint(os.environ.get('KALIBRAG_TEST_DOTENV_PROBE', 'ABSENT'))",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    assert "loaded_from_env" in cli_proc.stdout


def test_cli_version_flag():
    import kalibrag

    res = _run_cli("--version")
    assert res.returncode == 0
    assert f"kalibrag {kalibrag.__version__}" in res.stdout


def test_cli_validate_valid_and_invalid_configs(rag_project):
    tmp_path, config = rag_project
    ok = _run_cli("validate", "--config", str(config))
    assert ok.returncode == 0, ok.stderr
    assert "Config valid:" in ok.stdout
    assert "examples=1" in ok.stdout

    bad_ds = tmp_path / "bad_ds.yaml"
    bad_ds.write_text(config.read_text().replace("data.jsonl", "missing.jsonl"), encoding="utf-8")
    err_ds = _run_cli("validate", "--config", str(bad_ds))
    assert err_ds.returncode == 2
    assert "Config error:" in err_ds.stderr

    bad_track = tmp_path / "bad_track.yaml"
    bad_track.write_text(config.read_text().replace("track: rag", "track: nonexistent_track"), encoding="utf-8")
    err_track = _run_cli("validate", "--config", str(bad_track))
    assert err_track.returncode == 2
    assert "Config error:" in err_track.stderr


def test_cli_runs_show_and_delete(rag_project):
    tmp_path, config = rag_project
    runs_dir = str(tmp_path / ".kalibrag" / "runs")
    run_res = _run_cli("run", "--config", str(config), "--run-id", "inspect-me")
    assert run_res.returncode == 0

    show_txt = _run_cli("runs", "show", "inspect-me", "--runs-dir", runs_dir)
    assert show_txt.returncode == 0, show_txt.stderr
    assert "Run ID    : inspect-me" in show_txt.stdout
    assert "faithfulness:" in show_txt.stdout

    show_json = _run_cli("runs", "show", "inspect-me", "--runs-dir", runs_dir, "--json")
    assert show_json.returncode == 0, show_json.stderr
    parsed = json.loads(show_json.stdout)
    assert parsed["run_id"] == "inspect-me"

    del_res = _run_cli("runs", "delete", "inspect-me", "--runs-dir", runs_dir)
    assert del_res.returncode == 0, del_res.stderr
    assert "Deleted run: inspect-me" in del_res.stdout

    missing_res = _run_cli("runs", "show", "inspect-me", "--runs-dir", runs_dir)
    assert missing_res.returncode == 2
    assert "Config error:" in missing_res.stderr


def test_cli_compare_dataset_mode_and_arg_validation(tmp_path, monkeypatch):
    import kalibrag
    from kalibrag.api import ComparisonResult

    ds_path = tmp_path / "shadow.jsonl"
    ds_path.write_text(
        json.dumps({"id": "1", "input": "Q?", "output": "A.", "context": ["A."], "ground_truth_label": 1}) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "comp.json"

    captured_calls: list[dict[str, object]] = []

    def _fake_compare(examples, **kwargs):
        captured_calls.append({"n": len(examples), **kwargs})
        metrics = {
            "kalibrag": {
                "total": 1,
                "evaluated": 1,
                "coverage": 1.0,
                "accuracy": 1.0,
                "itt_accuracy": 1.0,
                "roc_auc": None,
                "ece": 0.0,
                "precision": 1.0,
                "recall": 1.0,
                "f1": 1.0,
                "faithful_mean": 1.0,
                "hallu_mean": None,
                "separation_gap": None,
                "mean_latency": 0.1,
                "error_rate": 0.0,
            }
        }
        return ComparisonResult(metrics, [])

    monkeypatch.setattr(kalibrag, "compare", _fake_compare)

    res = _run_cli(
        "compare",
        "--dataset",
        str(ds_path),
        "--frameworks",
        "kalibrag,zero_shot",
        "--judge-model",
        "gpt-4o-mini",
        "--output",
        str(out_json),
    )
    assert res.returncode == 0, res.stderr
    assert "| **`kalibrag`** | 100.0% |" in res.stdout
    assert out_json.is_file()
    assert json.loads(out_json.read_text(encoding="utf-8"))["framework_metrics"]["kalibrag"]["coverage"] == 1.0
    assert captured_calls[0]["frameworks"] == ["kalibrag", "zero_shot"]

    bad_args = _run_cli("compare")
    assert bad_args.returncode == 2
    assert "Config error:" in bad_args.stderr
