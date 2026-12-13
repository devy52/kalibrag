import pytest

from kalibrag.core.registry import registry


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path, monkeypatch):
    """Every test runs with CWD set to its own tmp_path. Without this,
    tests that go through Runner with default config (cache=True,
    cache_dir=".kalibrag/cache", a relative path) would write cache
    files into whatever the real CWD happens to be — polluting the repo
    directory instead of staying isolated per test. Subprocess-based CLI
    tests inherit this CWD too, since monkeypatch.chdir actually calls
    os.chdir() on the process.
    """
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _restore_global_registry():
    """Snapshot and restore global `registry` tables around every test so custom
    test registrations cannot leak across test modules."""
    snap_eval = dict(registry._evaluators)
    snap_adap = dict(registry._adapters)
    snap_judge = dict(registry._judge_backends)
    snap_rep = dict(registry._reporters)
    snap_met = dict(registry._metrics)
    try:
        yield
    finally:
        registry._evaluators.clear()
        registry._evaluators.update(snap_eval)
        registry._adapters.clear()
        registry._adapters.update(snap_adap)
        registry._judge_backends.clear()
        registry._judge_backends.update(snap_judge)
        registry._reporters.clear()
        registry._reporters.update(snap_rep)
        registry._metrics.clear()
        registry._metrics.update(snap_met)
