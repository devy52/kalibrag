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
        "kalibrag_version": "0.6.0",
        "ragas_version": "0.4.4",
        "datasets": {
            "ragbench": {
                "n": 60,
                "frameworks": {"kalibrag": {"itt_accuracy": 0.75}},
                "pairwise": {},
            }
        },
    }
    incoming = {
        "ragchecker_version": "0.1.9",
        "datasets": {
            "ragbench": {
                "n": 60,
                "frameworks": {"ragchecker": {"itt_accuracy": 0.62}},
                "pairwise": {"kalibrag_vs_ragchecker": {"accuracy_delta": 0.13}},
            }
        },
    }
    merged = suite.merge_framework_results(base, incoming)
    assert merged["ragchecker_version"] == "0.1.9"
    assert merged["ragas_version"] == "0.4.4"
    assert set(merged["datasets"]["ragbench"]["frameworks"]) == {"kalibrag", "ragchecker"}
    assert "kalibrag_vs_ragchecker" in merged["datasets"]["ragbench"]["pairwise"]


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
