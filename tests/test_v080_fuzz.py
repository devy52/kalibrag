"""Adversarial and property-based fuzz suite for v0.8.0 Phase B.

Purpose:
    Exercises 9 security- and correctness-critical parsers, normalizers,
    limiters, caches, and path validators using Hypothesis property testing.
Inputs / Outputs:
    Generates bounded synthetic inputs and uses ``tmp_path``; zero network or
    LLM calls.
Architecture Fit:
    Offline hardening suite protecting against unhandled exceptions, ReDoS
    backtracking, cache corruption crashes, path traversal, and fail-open
    score fabrication.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, given, settings, strategies as st
import pytest

from kalibrag.core.cache import FileCache
from kalibrag.core.context import normalize_context
from kalibrag.core.dataset import EvalExample, load_dataset
from kalibrag.core.rate_limiter import TokenBucketRateLimiter, _Bucket
from kalibrag.core.run_store import RunStore, _validate_run_id
from kalibrag.evaluators.graph import compute_cypher_validity
from kalibrag.judges.litellm_judge import LiteLLMJudge

_PARSER_SETTINGS = settings(
    max_examples=75,
    deadline=500,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
_IO_SETTINGS = settings(
    max_examples=75,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-10**9, 10**9),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=40),
)
_JSON_VALUES = st.recursive(
    _JSON_SCALARS,
    lambda children: st.one_of(
        st.lists(children, max_size=5),
        st.dictionaries(st.text(max_size=12), children, max_size=5),
    ),
    max_leaves=12,
)
_WRAPPED_SCORE_TEXT = st.one_of(
    st.text(max_size=120),
    _JSON_VALUES.map(lambda v: json.dumps(v, allow_nan=True)),
    st.text(max_size=80).map(lambda s: f"<think>{s}</think>\n```json\n{s}\n```"),
    st.text(max_size=80).map(lambda s: f"score: {s}"),
    st.integers(0, 60).map(lambda n: "]" + ',"":' * n + "}"),
)


@_PARSER_SETTINGS
@given(raw=_WRAPPED_SCORE_TEXT)
def test_fuzz_parse_score_fail_closed(raw: str) -> None:
    """_parse_score returns a finite [0.0, 1.0] float or raises ValueError."""
    try:
        score = LiteLLMJudge._parse_score(raw)
    except ValueError:
        return
    assert isinstance(score, float)
    assert math.isfinite(score)
    assert 0.0 <= score <= 1.0


@_PARSER_SETTINGS
@given(
    raw=st.one_of(
        _WRAPPED_SCORE_TEXT,
        st.integers(0, 120).map(lambda n: '{"claims": [' + ',"":' * n + "}"),
        st.text(max_size=100).map(
            lambda s: '{"claims": [{"claim": ' + json.dumps(s) + ', "verdict": "SUPPORTED"'
        ),
    )
)
def test_fuzz_parse_proof_payload_no_redos_or_unhandled(raw: str) -> None:
    """_parse_proof_payload returns (finite [0,1], dict) or raises ValueError quickly."""
    try:
        score, payload = LiteLLMJudge._parse_proof_payload(raw)
    except ValueError:
        return
    assert isinstance(score, float)
    assert math.isfinite(score)
    assert 0.0 <= score <= 1.0
    assert isinstance(payload, dict)


@_PARSER_SETTINGS
@given(
    raw=st.one_of(
        st.text(max_size=160),
        st.lists(
            st.tuples(
                st.text(max_size=30),
                st.sampled_from(["SUPPORTED", "UNGROUNDED", "CONTRADICTED", "INVALID", ""]),
            ),
            max_size=5,
        ).map(
            lambda items: '{"claims": ['
            + ", ".join(
                f'{{"claim": {json.dumps(c)}, "verdict": {json.dumps(v)}}}' for c, v in items
            )
        ),
    )
)
def test_fuzz_salvage_truncated_claims_contract(raw: str) -> None:
    """_salvage_truncated_claims returns claim/verdict dicts without crashing."""
    salvaged = LiteLLMJudge._salvage_truncated_claims(raw)
    assert isinstance(salvaged, list)
    for item in salvaged:
        assert isinstance(item, dict)
        assert "claim" in item or "verdict" in item


@_PARSER_SETTINGS
@given(
    raw_context=st.one_of(
        st.none(),
        st.booleans(),
        st.integers(),
        st.floats(allow_nan=True, allow_infinity=True),
        st.binary(max_size=24),
        st.text(max_size=40),
        st.lists(_JSON_VALUES, max_size=6),
        st.dictionaries(st.text(max_size=12), _JSON_VALUES, max_size=5),
    )
)
def test_fuzz_normalize_context_total(raw_context: Any) -> None:
    """normalize_context always returns (list[str] | None, list[dict]) cleanly."""
    texts, metas = normalize_context(raw_context)
    assert texts is None or (isinstance(texts, list) and all(isinstance(t, str) for t in texts))
    assert isinstance(metas, list)
    assert all(isinstance(m, dict) for m in metas)
    if texts is None:
        assert metas == []
    else:
        assert len(texts) == len(metas)


@_IO_SETTINGS
@given(
    mode=st.sampled_from(["jsonl", "csv", "memory"]),
    payload=st.text(max_size=120),
    rows=st.lists(_JSON_VALUES, max_size=4),
)
def test_fuzz_load_dataset_no_unexpected_exceptions(
    tmp_path: Path, mode: str, payload: str, rows: list[Any]
) -> None:
    """load_dataset returns list[EvalExample] or raises documented validation/parse errors."""
    expected_errors = (ValueError, TypeError, FileNotFoundError, json.JSONDecodeError, OSError)
    try:
        if mode == "jsonl":
            fp = tmp_path / "fuzz.jsonl"
            fp.write_text(payload, encoding="utf-8")
            result = load_dataset(fp)
        elif mode == "csv":
            fp = tmp_path / "fuzz.csv"
            fp.write_text(payload, encoding="utf-8")
            result = load_dataset(fp)
        else:
            result = load_dataset(rows)
    except expected_errors:
        return
    assert isinstance(result, list)
    assert len(result) > 0
    assert all(isinstance(ex, EvalExample) for ex in result)


@_PARSER_SETTINGS
@given(
    queries=st.one_of(
        st.none(),
        st.text(max_size=120),
        st.lists(st.text(max_size=80), max_size=6),
    )
)
def test_fuzz_compute_cypher_validity_bounds(queries: Any) -> None:
    """compute_cypher_validity never raises and stays in [0.0, 1.0] or None."""
    score = compute_cypher_validity(queries)
    if score is not None:
        assert isinstance(score, float)
        assert math.isfinite(score)
        assert 0.0 <= score <= 1.0


@_PARSER_SETTINGS
@given(
    capacity=st.floats(min_value=1e-3, max_value=1e6, allow_nan=False, allow_infinity=False),
    refill_rate=st.floats(min_value=1e-3, max_value=1e6, allow_nan=False, allow_infinity=False),
    ops=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=1e4, allow_nan=False, allow_infinity=False),
            st.floats(min_value=0.0, max_value=1e3, allow_nan=False, allow_infinity=False),
        ),
        max_size=15,
    ),
)
def test_fuzz_token_bucket_monotonic_finite_waits(
    capacity: float, refill_rate: float, ops: list[tuple[float, float]]
) -> None:
    """_Bucket produces finite non-negative wait times and rejects invalid numbers."""
    now = 0.0
    bucket = _Bucket(capacity=capacity, refill_rate_per_sec=refill_rate, clock=lambda: now)
    for amount, delta in ops:
        now += delta
        wait = bucket.reserve(amount)
        assert isinstance(wait, float)
        assert math.isfinite(wait)
        assert wait >= 0.0


@pytest.mark.parametrize(
    "bad_val", [float("nan"), float("inf"), float("-inf"), -0.1, 0.0, True, False]
)
def test_rate_limiter_rejects_invalid_numeric_inputs(bad_val: Any) -> None:
    """TokenBucketRateLimiter rejects NaN, inf, non-positive, and bool values."""
    with pytest.raises(ValueError):
        TokenBucketRateLimiter(requests_per_minute=bad_val)
    with pytest.raises(ValueError):
        TokenBucketRateLimiter(tokens_per_minute=bad_val)


@_IO_SETTINGS
@given(
    raw_bytes=st.one_of(
        st.binary(max_size=80),
        st.sampled_from([b"{", b"[]", b'"str"', b'{"score": "bad"}', b'{"score": NaN}']),
    )
)
def test_fuzz_file_cache_corruption_recovery(tmp_path: Path, raw_bytes: bytes) -> None:
    """FileCache returns None on corrupt/non-UTF-8/non-dict files and recovers on set()."""
    cache = FileCache(str(tmp_path / "cache"))
    cache.cache_dir.mkdir(parents=True, exist_ok=True)
    key = "corrupt_key"
    (cache.cache_dir / f"{key}.json").write_bytes(raw_bytes)

    assert cache.get_entry(key) is None or isinstance(cache.get_entry(key), dict)
    score_val = cache.get(key)
    if score_val is not None:
        assert isinstance(score_val, float)

    cache.set(key, 0.75, metadata={"source": "recovery"})
    assert cache.get(key) == 0.75
    entry = cache.get_entry(key)
    assert isinstance(entry, dict) and entry["score"] == 0.75


def test_file_cache_concurrent_corruption_and_writes(tmp_path: Path) -> None:
    """Concurrent writes and reads during corruption stay crash-free and atomic."""
    cache = FileCache(str(tmp_path / "concurrent_cache"))
    cache.cache_dir.mkdir(parents=True, exist_ok=True)
    key = "shared"

    def _worker(idx: int) -> None:
        if idx % 5 == 0:
            (cache.cache_dir / f"{key}.json").write_bytes(b"\xff\xfe{broken")
        else:
            cache.set(key, round((idx % 10) / 10.0, 2))
        _ = cache.get_entry(key)
        _ = cache.get(key)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(40)))

    cache.set(key, 1.0)
    assert cache.get(key) == 1.0
    assert list(cache.cache_dir.glob("*.tmp")) == []


@_IO_SETTINGS
@given(
    run_id=st.one_of(
        st.text(max_size=40),
        st.sampled_from(
            [
                "",
                ".",
                "..",
                "../secret",
                "a/b",
                "a\\b",
                "a\x00b",
                "C:Windows",
                "run..id",
                "ok-run_1.0",
            ]
        ),
    )
)
def test_fuzz_run_store_path_validation(tmp_path: Path, run_id: str) -> None:
    """_validate_run_id and RunStore never allow escaping runs_dir."""
    store = RunStore(str(tmp_path / "runs"))
    base = store.runs_dir.resolve()
    try:
        safe = _validate_run_id(run_id)
    except ValueError:
        with pytest.raises(ValueError):
            store.load(run_id)
        with pytest.raises(ValueError):
            store.delete(run_id)
        return
    resolved = store._resolve_path(safe)
    assert resolved.parent == base
    assert resolved.name == f"{safe}.json"
    with pytest.raises(FileNotFoundError):
        store.load(safe)


def test_hypothesis_counterexample_regressions(tmp_path: Path) -> None:
    """Deterministic regressions for counterexamples discovered by Hypothesis."""
    # Non-UTF-8 corrupt cache bytes must return None instead of crashing with UnicodeDecodeError.
    cache = FileCache(str(tmp_path / "cache"))
    cache.cache_dir.mkdir(parents=True, exist_ok=True)
    (cache.cache_dir / "bad_utf8.json").write_bytes(b"\x80")
    assert cache.get_entry("bad_utf8") is None
    assert cache.get("bad_utf8") is None

    # Non-dict/non-EvalExample items must fail loudly instead of leaking through to_eval_examples.
    with pytest.raises(TypeError, match="dict or EvalExample"):
        load_dataset([None])
    with pytest.raises(TypeError, match="dict or EvalExample"):
        load_dataset([42])
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("42\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        load_dataset(bad_jsonl)

