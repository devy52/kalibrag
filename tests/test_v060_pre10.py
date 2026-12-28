"""Tests for v0.6.0 pre-1.0 ergonomics, packaged zero-clone demo, and schema contracts.

Purpose:
    Verifies the packaged ``kalibrag demo`` assets, ``RecordedDemoJudge``,
    ``materialize_demo_files``, and outside-checkout CLI execution.
Inputs / Outputs:
    Uses repository fixtures and ``tmp_path`` directories; asserts zero API calls
    and clean exit codes.
Architecture Fit:
    Regression and contract suite for ``v0.6.0`` (``ADR-022``+).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from kalibrag.demo import (
    DEMO_CONFIG_FILE,
    DEMO_DATASET_FILE,
    DEMO_DEFAULT_DIR_NAME,
    DEMO_RESPONSES_FILE,
    RecordedDemoJudge,
    materialize_demo_files,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Invoke ``kalibrag.cli`` using the current interpreter from ``cwd``."""
    return subprocess.run(
        [sys.executable, "-m", "kalibrag.cli", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


def test_packaged_demo_assets_match_repo_fixtures() -> None:
    """Packaged demo payloads and dataset stay byte/value-identical to repo fixtures."""
    packaged_responses = json.loads(
        (REPO_ROOT / "kalibrag" / "data" / "demo" / DEMO_RESPONSES_FILE).read_text(
            encoding="utf-8"
        )
    )
    golden_responses = json.loads(
        (REPO_ROOT / "tests" / "fixtures" / "golden_judge_responses.json").read_text(
            encoding="utf-8"
        )
    )
    assert (
        packaged_responses["recorded_rag_example"]
        == golden_responses["recorded_rag_example"]
    )

    packaged_dataset = (
        REPO_ROOT / "kalibrag" / "data" / "demo" / DEMO_DATASET_FILE
    ).read_text(encoding="utf-8")
    example_dataset = (
        REPO_ROOT / "examples" / "rag_example" / DEMO_DATASET_FILE
    ).read_text(encoding="utf-8")
    assert packaged_dataset.splitlines() == example_dataset.splitlines()


def test_recorded_demo_judge_parses_all_prompt_kinds_and_rejects_unknown() -> None:
    """RecordedDemoJudge handles faithfulness, precision, relevancy, and unknown prompts."""
    judge = RecordedDemoJudge()

    # Supported faithfulness case
    s_sup, proof_sup = judge.score_with_proof(
        "You are an expert fact-checking judge\nQuestion: What year was the Eiffel Tower completed?"
    )
    assert s_sup == 1.0
    assert proof_sup["claims"][0]["verdict"] == "SUPPORTED"

    # Contradicted faithfulness case
    s_con, proof_con = judge.score_with_proof(
        "You are an expert fact-checking judge\nQuestion: What is the return window for clearance items?"
    )
    assert s_con == 0.0
    assert proof_con["claims"][0]["verdict"] == "CONTRADICTED"

    # Abstention faithfulness case
    s_abs, proof_abs = judge.score_with_proof(
        "You are an expert fact-checking judge\nQuestion: What is the customer support phone number?"
    )
    assert s_abs == 1.0
    assert proof_abs["claims"][0]["verdict"] == "SUPPORTED"

    # Scalar context_precision and answer_relevancy
    assert (
        judge.score(
            "You are grading how relevant the retrieved context\nWhat is the customer support phone number?"
        )
        == 0.0
    )
    assert (
        judge.score(
            "You are grading whether an answer actually addresses\nWhat is the boiling point of water at sea level?"
        )
        == 1.0
    )

    with pytest.raises(ValueError, match="unrecognized prompt"):
        judge.score("Completely unknown judge prompt header")


def test_materialize_demo_files_respects_overwrite(tmp_path: Path) -> None:
    """materialize_demo_files refuses to overwrite existing files unless overwrite=True."""
    dest = tmp_path / "demo_files"
    cfg_path = materialize_demo_files(dest)
    assert cfg_path == (dest / DEMO_CONFIG_FILE).resolve()
    assert cfg_path.is_file()
    assert (dest / DEMO_DATASET_FILE).is_file()

    with pytest.raises(FileExistsError, match="--overwrite"):
        materialize_demo_files(dest, overwrite=False)

    # Modify config and verify overwrite replaces it cleanly.
    cfg_path.write_text("# modified\n", encoding="utf-8")
    materialize_demo_files(dest, overwrite=True)
    assert "kalibrag.demo:RecordedDemoJudge" in cfg_path.read_text(encoding="utf-8")


def test_cli_demo_ephemeral_leaves_cwd_empty(tmp_path: Path) -> None:
    """``kalibrag demo`` runs offline outside repo checkout and leaves no stray files."""
    proc = _run_cli("demo", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert list(tmp_path.iterdir()) == []
    assert "Aggregate scores:" in proc.stdout
    assert "faithfulness:" in proc.stdout
    assert "context_precision:" in proc.stdout
    assert "answer_relevancy:" in proc.stdout
    assert "contradicted=1" in proc.stdout


def test_cli_demo_dir_and_overwrite_and_assert(tmp_path: Path) -> None:
    """``kalibrag demo --dir`` writes reproducible files passing ``kalibrag assert``."""
    target = tmp_path / "my-demo"
    proc = _run_cli("demo", "--dir", str(target), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert (target / DEMO_CONFIG_FILE).is_file()
    assert (target / DEMO_DATASET_FILE).is_file()
    assert (target / "report.md").is_file()

    # Re-running without --overwrite must fail with exit code 2 (ConfigError).
    dup = _run_cli("demo", "--dir", str(target), cwd=tmp_path)
    assert dup.returncode == 2
    assert "--overwrite" in dup.stderr

    # Re-running with --overwrite succeeds.
    over = _run_cli("demo", "--dir", str(target), "--overwrite", cwd=tmp_path)
    assert over.returncode == 0, over.stderr

    # Generated config.yaml runs cleanly with `kalibrag assert --isolated`.
    assert_proc = _run_cli(
        "assert", "--config", str(target / DEMO_CONFIG_FILE), "--isolated", cwd=tmp_path
    )
    assert assert_proc.returncode == 0, assert_proc.stderr


def test_cli_demo_keep_creates_default_folder(tmp_path: Path) -> None:
    """``kalibrag demo --keep`` writes assets into ``./kalibrag-demo``."""
    proc = _run_cli("demo", "--keep", cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    default_dir = tmp_path / DEMO_DEFAULT_DIR_NAME
    assert (default_dir / DEMO_CONFIG_FILE).is_file()
    assert (default_dir / DEMO_DATASET_FILE).is_file()
    assert (default_dir / "report.md").is_file()


def test_prepare_shared_eval_inputs_exported() -> None:
    """``prepare_shared_eval_inputs`` is exported at package root."""
    import kalibrag

    assert "prepare_shared_eval_inputs" in kalibrag.__all__
    assert callable(kalibrag.prepare_shared_eval_inputs)


def test_prepare_shared_eval_inputs_guards_graph_facts_none() -> None:
    """``graph_evidence='none'`` prevents graph-fact leakage in standalone ``RagEvaluator``."""
    from kalibrag import prepare_shared_eval_inputs
    from kalibrag.contracts.judge_backend import BaseJudgeBackend
    from kalibrag.evaluators.rag import RagEvaluator

    seen_prompts: list[str] = []

    class RecordingJudge(BaseJudgeBackend):
        def score(self, prompt: str) -> float:
            seen_prompts.append(prompt)
            return 1.0

        def score_with_proof(self, prompt: str) -> tuple[float, dict[str, object]]:
            seen_prompts.append(prompt)
            return 1.0, {
                "score": 1.0,
                "claims": [{"claim": "Alpha is a service.", "verdict": "SUPPORTED"}],
                "proof": None,
            }

    original_meta = {
        "graph_facts_retrieved": ["(:Alpha)-[:DEPENDS_ON]->(:Beta)"],
        "retrieved_triples": [("Alpha", "DEPENDS_ON", "Beta")],
        "include_graph_facts_in_prompt": True,
    }
    shared_ctx, safe_meta = prepare_shared_eval_inputs(
        ["Alpha is a service."], original_meta, graph_evidence="none"
    )

    assert shared_ctx == ["Alpha is a service."]
    assert safe_meta["include_graph_facts_in_prompt"] is False
    # Caller metadata must remain unmutated.
    assert original_meta["include_graph_facts_in_prompt"] is True

    evaluator = RagEvaluator(judge=RecordingJudge(), metrics=["faithfulness"])
    prepared = evaluator._prepare_context_text(shared_ctx, safe_meta)
    assert "[graph]" not in prepared
    assert "Knowledge Graph Fact" not in prepared
    assert "Beta" not in prepared

    evaluator.evaluate(
        example_input="What is Alpha?",
        output="Alpha is a service.",
        reference=None,
        context=shared_ctx,
        metadata=safe_meta,
    )
    assert len(seen_prompts) == 1
    assert "(:Alpha)-[:DEPENDS_ON]->(:Beta)" not in seen_prompts[0]
    assert "Knowledge Graph Fact" not in seen_prompts[0]
    assert "DEPENDS_ON" not in seen_prompts[0]
    assert "Beta" not in seen_prompts[0]


def test_prepare_shared_eval_inputs_oracle_no_duplication() -> None:
    """``graph_evidence='oracle'`` appends non-SupportingContext triples exactly once."""
    from kalibrag import prepare_shared_eval_inputs
    from kalibrag.evaluators.rag import RagEvaluator
    from kalibrag.judges.dummy_judge import DummyJudgeBackend

    original_meta = {
        "graph_facts_retrieved": [
            "(:Alpha)-[:DEPENDS_ON]->(:Beta)",
            "(:Alpha)-[:FACT]->(:SupportingContext)",
        ]
    }
    shared_ctx, safe_meta = prepare_shared_eval_inputs(
        ["Alpha is a service."], original_meta, graph_evidence="oracle"
    )

    assert len(shared_ctx) == 2
    assert "[graph] (:Alpha)-[:DEPENDS_ON]->(:Beta)" in shared_ctx[1]
    assert all("SupportingContext" not in item for item in shared_ctx)
    assert safe_meta["include_graph_facts_in_prompt"] is False
    assert "include_graph_facts_in_prompt" not in original_meta

    evaluator = RagEvaluator(judge=DummyJudgeBackend(), metrics=["faithfulness"])
    prepared = evaluator._prepare_context_text(shared_ctx, safe_meta)
    assert prepared.count("(:Alpha)-[:DEPENDS_ON]->(:Beta)") == 1
    assert "SupportingContext" not in prepared


def test_prepare_shared_eval_inputs_none_meta_and_invalid_mode() -> None:
    """Handles ``metadata=None`` cleanly and rejects invalid ``graph_evidence`` values."""
    from kalibrag import build_normalized_context, prepare_shared_eval_inputs

    shared_ctx, safe_meta = prepare_shared_eval_inputs(["Passage 1"], metadata=None)
    assert shared_ctx == ["Passage 1"]
    assert safe_meta == {"include_graph_facts_in_prompt": False}

    # build_normalized_context remains backwards-compatible and returns list[str].
    plain_ctx = build_normalized_context(["Passage 1"], metadata=None)
    assert plain_ctx == ["Passage 1"]

    with pytest.raises(ValueError, match="Unsupported graph_evidence"):
        prepare_shared_eval_inputs(["Passage 1"], graph_evidence="invalid")


def test_run_store_schema_version_and_legacy_v04_compat(tmp_path: Path) -> None:
    """New snapshots write schema_version='1.0' and legacy snapshots load/show/diff cleanly."""
    from kalibrag.core.config import EvalConfig
    from kalibrag.core.run_store import (
        LEGACY_RUN_STORE_SCHEMA_VERSION,
        RUN_STORE_SCHEMA_VERSION,
        RunStore,
    )
    from kalibrag.core.runner import EvalResult

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    store = RunStore(str(runs_dir))

    # Hand-crafted legacy v0.4.3 snapshot lacking schema_version, judge_latency, repeat_summary.
    legacy_payload = {
        "run_id": "legacy-v043",
        "created_at": "2026-10-01 00:00:00 UTC",
        "track": "rag",
        "dataset": "legacy.jsonl",
        "adapter": "static",
        "judge_backend": "dummy",
        "judge_model": "dummy-v1",
        "judge_config": {"faithfulness_mode": "strict"},
        "aggregate": {"faithfulness": 1.0},
        "error_count": 0,
        "error_rate": 0.0,
        "per_example": [
            {
                "id": "ex-1",
                "input": "What is the return window?",
                "output": "30 days.",
                "scores": {"faithfulness": 1.0},
            }
        ],
    }
    legacy_path = runs_dir / "legacy-v043.json"
    legacy_path.write_text(json.dumps(legacy_payload, indent=2), encoding="utf-8")

    # Legacy file loads with "0.x-legacy" without modifying disk.
    loaded_legacy = store.load("legacy-v043")
    assert loaded_legacy["schema_version"] == LEGACY_RUN_STORE_SCHEMA_VERSION
    assert "schema_version" not in json.loads(legacy_path.read_text(encoding="utf-8"))

    # Fresh v1.0 snapshot includes schema_version == "1.0".
    cfg = EvalConfig(track="rag", dataset="new.jsonl", adapter="static", judge_backend="dummy")
    new_result = EvalResult(
        config=cfg,
        per_example=[
            {
                "id": "ex-1",
                "input": "What is the return window?",
                "output": "14 days.",
                "scores": {"faithfulness": 0.2},
            }
        ],
    )
    store.save(new_result, run_id="new-v10")
    loaded_new = store.load("new-v10")
    assert loaded_new["schema_version"] == RUN_STORE_SCHEMA_VERSION == "1.0"

    # CLI `runs show` displays schema version for legacy and --json emits it.
    show_proc = _run_cli("runs", "show", "legacy-v043", "--runs-dir", str(runs_dir), cwd=tmp_path)
    assert show_proc.returncode == 0, show_proc.stderr
    assert f"Schema    : {LEGACY_RUN_STORE_SCHEMA_VERSION}" in show_proc.stdout

    show_json = _run_cli(
        "runs", "show", "legacy-v043", "--runs-dir", str(runs_dir), "--json", cwd=tmp_path
    )
    assert show_json.returncode == 0, show_json.stderr
    assert json.loads(show_json.stdout)["schema_version"] == LEGACY_RUN_STORE_SCHEMA_VERSION

    # CLI `diff` compares legacy v0.4.3 snapshot against new v1.0 snapshot and catches drop.
    diff_proc = _run_cli(
        "diff", "legacy-v043", "new-v10", "--runs-dir", str(runs_dir), cwd=tmp_path
    )
    assert diff_proc.returncode == 0, diff_proc.stderr
    assert "faithfulness" in diff_proc.stdout
    assert "1.000 -> 0.200" in diff_proc.stdout


def test_run_store_rejects_corrupt_snapshots(tmp_path: Path) -> None:
    """RunStore.load raises ValueError on non-dict JSON or missing/non-list per_example."""
    from kalibrag.core.run_store import RunStore

    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    store = RunStore(str(runs_dir))

    (runs_dir / "bad-list.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt stored run 'bad-list'"):
        store.load("bad-list")

    (runs_dir / "bad-examples.json").write_text(
        json.dumps({"run_id": "bad-examples", "per_example": "not-a-list"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Corrupt stored run 'bad-examples'"):
        store.load("bad-examples")


def test_file_cache_schema_version_and_legacy_v3_read(tmp_path: Path) -> None:
    """FileCache.set writes schema_version='v3' and still reads legacy v3 entries."""
    from kalibrag.core.cache import CACHE_SCHEMA_VERSION, FileCache

    cache = FileCache(str(tmp_path / "cache"))
    cache.set("fresh-key", 0.75)
    entry = cache.get_entry("fresh-key")
    assert entry is not None
    assert entry["schema_version"] == CACHE_SCHEMA_VERSION == "v3"
    assert cache.get("fresh-key") == 0.75

    # Legacy v3 entry lacking schema_version stays readable.
    legacy_file = tmp_path / "cache" / "legacy-key.json"
    legacy_file.write_text(json.dumps({"score": 0.42}), encoding="utf-8")
    assert cache.get_entry("legacy-key") == {"score": 0.42}
    assert cache.get("legacy-key") == 0.42


def test_eval_config_rejects_bool_max_concurrency() -> None:
    """EvalConfig rejects boolean values for both max_concurrency and repeats."""
    from kalibrag.core.config import EvalConfig

    for bad in (True, False):
        with pytest.raises(ValueError, match="max_concurrency must be an integer >= 1"):
            EvalConfig(
                track="rag",
                dataset="d.jsonl",
                adapter="static",
                max_concurrency=bad,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="repeats must be an integer >= 1"):
            EvalConfig(
                track="rag",
                dataset="d.jsonl",
                adapter="static",
                repeats=bad,  # type: ignore[arg-type]
            )


def test_cli_exit_code_contract(tmp_path: Path) -> None:
    """Verify documented CLI exit codes: 1 on threshold fail, 2 on invalid config."""
    ds = tmp_path / "data.jsonl"
    ds.write_text(
        json.dumps({"input": "Q", "output": "wrong", "reference": "right"}) + "\n",
        encoding="utf-8",
    )
    failing_cfg = tmp_path / "fail_threshold.yaml"
    failing_cfg.write_text(
        "track: text_similarity\n"
        f"dataset: {ds.name}\n"
        "adapter: static\n"
        "metrics: [exact_match]\n"
        "thresholds:\n"
        "  - metric: exact_match\n"
        "    min: 1.0\n",
        encoding="utf-8",
    )
    assert_proc = _run_cli("assert", "--config", str(failing_cfg), "--isolated", cwd=tmp_path)
    assert assert_proc.returncode == 1

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("track: rag\nadapters: broken\n", encoding="utf-8")
    validate_proc = _run_cli("validate", "--config", str(bad_cfg), cwd=tmp_path)
    assert validate_proc.returncode == 2
