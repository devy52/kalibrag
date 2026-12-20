from __future__ import annotations

import pytest

from kalibrag.core.config import EvalConfig
from kalibrag.core.run_store import RunStore, generate_run_id
from kalibrag.core.runner import EvalResult


def _make_result(track="generic"):
    config = EvalConfig(track=track, dataset="d.jsonl", adapter="static")
    per_example = [{"input": "q", "output": "a", "reference": None, "context": None, "scores": {"quality": 0.8}}]
    return EvalResult(config, per_example, cache_stats={"hits": 1, "misses": 2})


def test_generate_run_id_is_unique():
    ids = {generate_run_id() for _ in range(20)}
    assert len(ids) == 20


def test_save_and_load_roundtrip(tmp_path):
    store = RunStore(str(tmp_path / "runs"))
    result = _make_result()

    run_id = store.save(result, run_id="my-baseline")
    assert run_id == "my-baseline"

    loaded = store.load("my-baseline")
    assert loaded["run_id"] == "my-baseline"
    assert loaded["track"] == "generic"
    assert loaded["dataset"] == "d.jsonl"
    assert loaded["aggregate"] == {"quality": 0.8}
    assert loaded["cache_stats"] == {"hits": 1, "misses": 2}
    assert loaded["per_example"] == result.per_example
    assert "created_at" in loaded


def test_save_without_run_id_autogenerates_one(tmp_path):
    store = RunStore(str(tmp_path / "runs"))
    run_id = store.save(_make_result())
    assert run_id  # non-empty
    assert store.load(run_id)["run_id"] == run_id


def test_load_missing_run_raises_with_helpful_message(tmp_path):
    store = RunStore(str(tmp_path / "runs"))
    store.save(_make_result(), run_id="exists")

    with pytest.raises(FileNotFoundError, match="exists"):
        store.load("does-not-exist")


def test_load_missing_run_with_no_runs_at_all(tmp_path):
    store = RunStore(str(tmp_path / "empty_runs"))
    with pytest.raises(FileNotFoundError, match="No runs stored yet"):
        store.load("anything")


def test_list_runs_empty_when_dir_missing(tmp_path):
    store = RunStore(str(tmp_path / "never_created"))
    assert store.list_runs() == []


def test_list_runs_sorted(tmp_path):
    store = RunStore(str(tmp_path / "runs"))
    store.save(_make_result(), run_id="run-b")
    store.save(_make_result(), run_id="run-a")
    store.save(_make_result(), run_id="run-c")
    assert store.list_runs() == ["run-a", "run-b", "run-c"]


def test_run_artifact_is_plain_readable_json(tmp_path):
    """Auditability requirement, same as the cache: a stored run must be a
    plain file, openable and readable, not opaque."""
    import json

    runs_dir = tmp_path / "runs"
    store = RunStore(str(runs_dir))
    store.save(_make_result(), run_id="check-me")

    files = list(runs_dir.glob("*.json"))
    assert len(files) == 1
    data = json.loads(files[0].read_text())
    assert data["run_id"] == "check-me"


def test_delete_run_removes_snapshot_and_missing_raises(tmp_path):
    store = RunStore(str(tmp_path / "runs"))
    store.save(_make_result(), run_id="to-delete")
    assert store.list_runs() == ["to-delete"]

    store.delete("to-delete")
    assert store.list_runs() == []

    with pytest.raises(FileNotFoundError, match="No runs stored yet"):
        store.delete("to-delete")


def test_bf008_run_store_records_effective_judge_config_and_redacts_secrets(tmp_path):
    import json

    config = EvalConfig(
        track="rag",
        dataset="d.jsonl",
        adapter="static",
        judge_backend="litellm",
        judge_model="gpt-4o-mini",
        faithfulness_mode="proportional",
        evaluator_config={"extraction_mode": "decoupled"},
        judge_config={
            "temperature": 0.2,
            "max_tokens": 4096,
            "api_key": "sk-super-secret-value-1",
            "extra_headers": {"Authorization": "Bearer secret-header-2"},
            "authorization": "Bearer secret-auth-3",
            "aws_secret_access_key": "aws-secret-4",
            "custom_token": "tok-secret-5",
            "nested": {"safe_opt": True, "client_secret": "nested-secret-6"},
        },
    )
    result = EvalResult(config, [{"input": "q", "output": "a", "scores": {"faithfulness": 1.0}}])
    runs_dir = tmp_path / "runs"
    store = RunStore(str(runs_dir))
    store.save(result, run_id="bf008-check")

    raw_text = (runs_dir / "bf008-check.json").read_text(encoding="utf-8")
    for leaked in (
        "sk-super-secret-value-1",
        "secret-header-2",
        "secret-auth-3",
        "aws-secret-4",
        "tok-secret-5",
        "nested-secret-6",
    ):
        assert leaked not in raw_text

    loaded = json.loads(raw_text)
    jc = loaded["judge_config"]
    assert jc["temperature"] == 0.2
    assert jc["max_tokens"] == 4096
    assert jc["faithfulness_mode"] == "proportional"
    assert jc["extraction_mode"] == "decoupled"
    assert jc["nested"] == {"safe_opt": True}

    # Default litellm temperature & max_tokens populated when omitted
    default_cfg = EvalConfig(
        track="rag",
        dataset="d.jsonl",
        adapter="static",
        judge_backend="litellm",
        judge_model="gpt-4o-mini",
    )
    store.save(EvalResult(default_cfg, []), run_id="bf008-defaults")
    default_jc = store.load("bf008-defaults")["judge_config"]
    assert default_jc["temperature"] == 0.0
    assert default_jc["max_tokens"] == 8192
    assert default_jc["faithfulness_mode"] == "strict"
