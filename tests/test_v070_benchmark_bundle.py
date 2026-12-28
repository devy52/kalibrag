"""Offline tests for the v0.7.0 benchmark runner, unseen holdout, and SVG determinism.

Purpose:
    Verifies the disjoint 24-row unseen holdout schema, dataset manifest SHA-256
    checking, calibration/conformal/PPI summarization, isolated framework merging,
    dry-run CLI execution, and deterministic benchmark SVG rendering.
Inputs / Outputs:
    Uses local fixtures and ``tmp_path``; performs zero network or LLM calls.
Architecture Fit:
    Offline regression suite guarding ``v0.7.0`` reproducibility invariants.
"""

from __future__ import annotations

from collections import Counter
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from kalibrag.core.dataset import to_eval_examples

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = REPO_ROOT / "examples" / "v070_benchmark_suite.py"
HOLDOUT_PATH = REPO_ROOT / "examples" / "v070_unseen_holdout.jsonl"
RENDER_BENCH_PATH = REPO_ROOT / "tools" / "render_benchmark.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_unseen_holdout_integrity_and_sdk_loading() -> None:
    """Holdout has 24 unique rows: 8 per category with exact 4/4 binary label balance."""
    suite = _load_module("v070_suite_holdout", SUITE_PATH)
    rows = suite.load_holdout_examples(HOLDOUT_PATH)
    assert len(rows) == 24

    by_cat = Counter(r["metadata"]["category"] for r in rows)
    assert by_cat == {"multi_hop": 8, "abstention": 8, "temporal": 8}

    for cat in ("multi_hop", "abstention", "temporal"):
        labels = Counter(
            r["metadata"]["ground_truth_label"]
            for r in rows
            if r["metadata"]["category"] == cat
        )
        assert labels == {0: 4, 1: 4}

    temporal_rows = [r for r in rows if r["metadata"]["category"] == "temporal"]
    for row in temporal_rows:
        meta = row["metadata"]
        assert "reference_date" in meta
        assert isinstance(meta.get("context_metadata"), list)
        assert len(meta["context_metadata"]) == len(row["context"])

    examples = to_eval_examples(rows)
    assert len(examples) == 24


def test_compute_calibration_summary_outputs_metrics() -> None:
    """Calibration summary computes raw, isotonic, conformal, and PPI fields cleanly."""
    suite = _load_module("v070_suite_cal", SUITE_PATH)
    scores = [0.95, 0.90, 0.85, 0.70, 0.80, 0.65, 0.15, 0.25, 0.10, 0.35, 0.20, 0.40]
    labels = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

    summary = suite.compute_calibration_summary(scores, labels)
    assert summary["n"] == 12
    assert summary["itt_accuracy"] == 1.0
    assert summary["roc_auc"] == 1.0
    assert 0.0 <= summary["raw_ece"] <= 1.0
    assert 0.0 <= summary["raw_brier"] <= 1.0
    assert summary["isotonic"] is not None
    assert 0.0 <= summary["isotonic"]["calibrated_ece"] <= 1.0
    assert 0.0 <= summary["isotonic"]["calibrated_brier"] <= 1.0
    assert summary["conformal"] is not None
    assert 0.0 <= summary["conformal"]["empirical_coverage"] <= 1.0
    assert summary["ppi"] is not None
    assert 0.0 <= summary["ppi"]["ci_low"] <= summary["ppi"]["ci_high"] <= 1.0


def test_verify_dataset_manifest_checks_sha256(tmp_path: Path) -> None:
    """verify_dataset_manifest accepts matching SHA-256 and rejects tampered files."""
    suite = _load_module("v070_suite_manifest", SUITE_PATH)
    ds = tmp_path / "sample.jsonl"
    ds.write_text('{"id": "1"}\n', encoding="utf-8")
    digest = suite.sha256_file(ds)

    manifest = {
        "datasets": {
            "sample": {
                "path": str(ds),
                "count": 1,
                "sha256": digest,
            }
        }
    }
    (tmp_path / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    verified = suite.verify_dataset_manifest(tmp_path)
    assert verified["sample"]["sha256"] == digest

    ds.write_text('{"id": "tampered"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        suite.verify_dataset_manifest(tmp_path)


def test_merge_framework_results_preserves_existing() -> None:
    """merge_framework_results merges isolated ragchecker without overwriting kalibrag."""
    suite = _load_module("v070_suite_merge", SUITE_PATH)
    base = {
        "litellm_version": "1.80.0",
        "ragas_version": "0.4.4",
        "datasets": {"ragbench": {
            "n": 3,
            "frameworks": {"kalibrag": {"evaluated": 2, "itt_accuracy": 0.6667}},
            "comparison_rows": {
                "a": {"ground_truth_label": 1, "kalibrag": 1},
                "b": {"ground_truth_label": 0, "kalibrag": 0},
                "c": {"ground_truth_label": 0, "kalibrag": None},
            },
        }},
    }
    incoming = {
        "litellm_version": "1.115.1",
        "ragchecker_version": "0.1.9",
        "datasets": {"ragbench": {
            "n": 3,
            "frameworks": {"ragchecker": {"evaluated": 2, "itt_accuracy": 0.3333}},
            "comparison_rows": {
                "c": {"ground_truth_label": 0, "ragchecker": None},
                "b": {"ground_truth_label": 0, "ragchecker": 1},
                "a": {"ground_truth_label": 1, "ragchecker": 1},
            },
        }},
    }
    identity = dict(model="test", api_base=None, max_tokens=8192, temperature=0.0,
                    prompt_version="2.5.0", kalibrag_version="0.7.0",
                    dataset_sha256={"ragbench_60": "abc"})
    base.update(identity)
    incoming.update(identity)
    for change in ({"model": "other"}, {"dataset_sha256": {"ragbench_60": "xyz"}},
                   {"max_tokens": 10}, {"prompt_version": "other"}):
        with pytest.raises(ValueError, match="Incompatible"):
            suite.merge_framework_results(base, {**incoming, **change})
    merged = suite.merge_framework_results(base, incoming)
    assert merged["ragchecker_version"] == "0.1.9"
    assert merged["ragas_version"] == "0.4.4"
    assert set(merged["datasets"]["ragbench"]["frameworks"]) == {"kalibrag", "ragchecker"}
    pair = merged["datasets"]["ragbench"]["pairwise"]["kalibrag_vs_ragchecker"]
    assert pair["common_evaluated"] == 2
    assert pair["accuracy_delta"] == 0.5
    assert merged["litellm_version"] == "1.80.0"
    assert merged["ragchecker_litellm_version"] == "1.115.1"
    with pytest.raises(ValueError, match="Overlapping"):
        suite.merge_framework_results(merged, incoming)
    with pytest.raises(ValueError, match="Incompatible framework"):
        suite.merge_framework_results(base, {**incoming, "ragas_version": "other"})
    with pytest.raises(ValueError, match="Incompatible framework"):
        suite.merge_framework_results(base, {**incoming, "datasets": {}})


def test_benchmark_suite_dry_run_exits_zero() -> None:
    """examples/v070_benchmark_suite.py --mode dry-run runs offline with zero API calls."""
    proc = subprocess.run(
        [sys.executable, str(SUITE_PATH), "--mode", "dry-run"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "dry-run ok:" in proc.stdout
    assert "holdout=24" in proc.stdout


def test_render_benchmark_is_byte_identical() -> None:
    """tools/render_benchmark.py and render_validation.py match committed SVGs byte-for-byte."""
    bench_renderer = _load_module("render_benchmark_check", RENDER_BENCH_PATH)
    data = json.loads(
        (REPO_ROOT / "docs" / "v070-benchmark-results.json").read_text(encoding="utf-8")
    )
    rendered_bench = bench_renderer.render(data)
    assert rendered_bench == bench_renderer.render(data)
    assert rendered_bench == (REPO_ROOT / "docs" / "assets" / "kalibrag-benchmark.svg").read_text(
        encoding="utf-8"
    )

    val_renderer = _load_module(
        "render_validation_check", REPO_ROOT / "tools" / "render_validation.py"
    )
    rendered_val = val_renderer.render()
    assert rendered_val == val_renderer.render()
    assert rendered_val == (REPO_ROOT / "docs" / "assets" / "kalibrag-validation.svg").read_text(
        encoding="utf-8"
    )

def test_calibration_errors_never_earn_credit() -> None:
    suite = _load_module("v070_itt", SUITE_PATH)
    rows = [{"id": str(i), "ground_truth_label": i % 2} for i in range(8)]
    failed = suite._summarize_holdout_rows(rows, {})
    assert failed["calibration"]["itt_accuracy"] == 0
    assert failed["calibration"]["raw_brier"] is None
    assert failed["by_category"]["all"] == {"passed": 0, "total": 8}
    results: dict[str, dict[str, object]] = {str(i): {"scores": {"faithfulness": score}}
               for i, score in enumerate([0, 1, float("nan"), True, -1, 2, 0, None])}
    results["6"]["error"] = "failed"
    summary = suite._summarize_holdout_rows(rows, results)
    assert summary["error_count"] == 6
    assert summary["calibration"]["itt_accuracy"] == 0.25
    assert summary["calibration"]["raw_brier"] == 0
    assert summary["calibration"]["n_scored"] == 2


def test_checkpoint_identity(tmp_path: Path) -> None:
    suite = _load_module("v070_checkpoint", SUITE_PATH)
    args = [tmp_path, "cal", [{"id": "1", "input": "a"}], "model", None, 8192, "single_pass"]
    original = suite._checkpoint_path(*args)
    assert original == suite._checkpoint_path(*args)
    for i, replacement in enumerate(["shadow", [{"id": "1", "input": "b"}], "new",
                                     "https://example.org", 4096, "decoupled"], start=1):
        changed = args.copy()
        changed[i] = replacement
        assert original != suite._checkpoint_path(*changed)
    with pytest.raises(ValueError, match="unique"):
        suite._checkpoint_path(tmp_path, "cal", [{"id": "1"}] * 2, "model", None, 8, "decoupled")


def test_release_calibration_totals() -> None:
    """Cross-check saved ITT and error counts independently of the runner."""
    data = json.loads((REPO_ROOT / "docs/v070-calibration-results.json").read_text(encoding="utf-8"))
    for judge in data["judges"].values():
        for dataset in judge["datasets"].values():
            for mode in dataset["modes"].values():
                n = dataset["n"]
                assert len({row["id"] for row in mode["rows"]}) == n
                valid = [row for row in mode["rows"] if not row["error"]]
                assert len(valid) == n - mode["error_count"] == mode["calibration"]["n_scored"]
                passed = sum(group["passed"] for group in mode["by_category"].values())
                assert mode["calibration"]["itt_accuracy"] == round(passed / n, 4)
                assert passed <= len(valid)


def test_calibration_rejects_incompatible_output(tmp_path: Path) -> None:
    suite = _load_module("v070_incompatible", SUITE_PATH)
    output = tmp_path / "results.json"
    identity = {"kalibrag_version": suite.kalibrag.__version__,
                "prompt_version": suite.PROOF_PROMPT_VERSION}
    for payload in [
        {**identity, "datasets": {}},
        {**identity, "judges": {"cloud": {"model": "another", "api_base": None,
                                        "datasets": {}, "temperature": 0.0}}},
    ]:
        output.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="Incompatible"):
            suite.run_calibration_suite(
                judge_label="cloud", judge_model="test", api_base=None, api_key=None,
                holdout_path=REPO_ROOT / "examples/v070_unseen_holdout.jsonl",
                extra_dataset=None, modes=["single_pass"], checkpoint_dir=tmp_path,
                workers=1, max_tokens=8192, output_path=output,
            )
        assert json.loads(output.read_text(encoding="utf-8")) == payload


def test_published_ragchecker_comparison() -> None:
    suite = _load_module("v070_pair", SUITE_PATH)
    payload = json.loads((REPO_ROOT / "docs/v070-benchmark-results.json").read_text(encoding="utf-8"))
    assert suite.verify_ragchecker_comparison(payload) == 52
    dataset = payload["datasets"]["ragbench"]
    dataset["pairwise"]["kalibrag_vs_ragchecker"]["accuracy_delta"] = 0
    with pytest.raises(ValueError, match="recorded statistics"):
        suite.verify_ragchecker_comparison(payload)


def test_isolated_ragchecker_row_integrity() -> None:
    suite = _load_module("v070_row_integrity", SUITE_PATH)
    target = {"n": 1, "comparison_rows": {"a": {"ground_truth_label": 1, "kalibrag": 1}}}
    for rows, error in [
        ({}, "matching"),
        ({"b": {"ground_truth_label": 1}}, "matching"),
        ({"a": {"ground_truth_label": 0}}, "label"),
        ({"a": {"ground_truth_label": 1, "ragchecker": 1.1}}, "score"),
    ]:
        with pytest.raises(ValueError, match=error):
            suite._merge_ragchecker_scores(target, {"comparison_rows": rows})


def test_resolve_cli_path_blocks_traversal() -> None:
    """CLI path resolver accepts cwd/repo paths and rejects escapes or NUL bytes."""
    suite = _load_module("v070_cli_path", SUITE_PATH)
    rel_resolved = suite._resolve_cli_path(Path("docs/v070-benchmark-results.json"), label="test")
    assert rel_resolved == (Path.cwd() / "docs" / "v070-benchmark-results.json").resolve()
    repo_target = REPO_ROOT / "docs" / "v070-benchmark-results.json"
    assert suite._resolve_cli_path(repo_target, label="test") == repo_target.resolve()
    with pytest.raises(ValueError, match="NUL"):
        suite._resolve_cli_path(Path("bad\x00name.json"), label="test")
    outside = REPO_ROOT.parent / "__outside_kalibrag_test__.json"
    with pytest.raises(ValueError, match="outside"):
        suite._resolve_cli_path(outside, label="test")

