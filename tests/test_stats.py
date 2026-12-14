"""Unit tests for pure-Python statistical comparison primitives in ``kalibrag.core.stats``."""

from __future__ import annotations

import pytest

import kalibrag
from kalibrag.core.stats import (
    cohens_kappa,
    mcnemar_test,
    paired_bootstrap_test,
    pearson_r,
    roc_auc_score,
    spearman_rho,
    wilson_ci,
)


def test_stats_exports_on_top_level_package() -> None:
    for symbol in (
        "roc_auc_score",
        "wilson_ci",
        "mcnemar_test",
        "cohens_kappa",
        "pearson_r",
        "spearman_rho",
        "paired_bootstrap_test",
    ):
        assert hasattr(kalibrag, symbol)


def test_roc_auc_score_analytical_ties_and_single_class() -> None:
    assert roc_auc_score([1, 1], [0.9, 0.8]) is None
    assert roc_auc_score([0, 0], [0.1, 0.2]) is None
    assert roc_auc_score([1, 0], [0.9, 0.1]) == 1.0
    assert roc_auc_score([1, 0], [0.1, 0.9]) == 0.0
    assert roc_auc_score([1, 0], [0.5, 0.5]) == 0.5
    # Tied pair plus one higher positive: ranks [1, 2.5, 2.5] -> pos sum = 5.5 -> (5.5 - 3)/2 -> wait:
    # Scores [0.2, 0.5, 0.5], labels [0, 0, 1] -> ranks 1 (neg), 2.5 (neg), 2.5 (pos) -> U = 2.5 - 1 = 1.5 -> 1.5 / 2 = 0.75
    assert roc_auc_score([0, 0, 1], [0.2, 0.5, 0.5]) == 0.75

    with pytest.raises(ValueError, match="binary"):
        roc_auc_score([0.5, 1], [0.1, 0.9])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Length mismatch"):
        roc_auc_score([1], [0.1, 0.2])


def test_wilson_ci_bounds_and_zero_total() -> None:
    assert wilson_ci(0, 0) == (0.0, 0.0)
    low, high = wilson_ci(45, 50)
    assert 0.78 < low < 0.90 < high < 0.96
    lo_all, hi_all = wilson_ci(20, 20)
    assert hi_all == 1.0 and lo_all > 0.8

    with pytest.raises(ValueError, match="successes"):
        wilson_ci(6, 5)


def test_mcnemar_exact_and_large_discordant_n() -> None:
    eq = mcnemar_test([True, False, True], [True, False, True])
    assert eq == {"b": 0, "c": 0, "discordant": 0, "p_value": 1.0}

    sig = mcnemar_test([True] * 15, [False] * 15)
    assert sig["b"] == 15
    assert sig["c"] == 0
    assert sig["discordant"] == 15
    assert sig["p_value"] < 0.0001

    large = mcnemar_test([True] * 600 + [False] * 600, [False] * 600 + [True] * 600)
    assert large["discordant"] == 1200
    assert large["p_value"] == 1.0


def test_cohens_kappa_and_correlations() -> None:
    perfect = cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0])
    assert perfect == {"agreement": 1.0, "kappa": 1.0}

    constant_same = cohens_kappa([1, 1, 1], [1, 1, 1])
    assert constant_same == {"agreement": 1.0, "kappa": 1.0}

    partial = cohens_kappa([1, 1, 0, 0, 1], [1, 0, 0, 0, 1])
    assert partial["agreement"] == 0.8
    assert 0.5 < partial["kappa"] < 0.7

    assert pearson_r([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == 1.0
    assert pearson_r([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == -1.0
    assert pearson_r([1.0, 1.0], [2.0, 3.0]) is None
    assert spearman_rho([1.0, 2.0, 100.0], [10.0, 20.0, 30.0]) == 1.0
    assert spearman_rho([1.0], [2.0]) is None


def test_paired_bootstrap_test_mean_and_roc_auc() -> None:
    mean_res = paired_bootstrap_test(
        [0.9, 0.95, 0.85, 0.92, 0.88, 0.91],
        [0.4, 0.45, 0.35, 0.42, 0.38, 0.41],
        metric="mean",
        n_boot=200,
        seed=42,
    )
    assert mean_res["delta"] == pytest.approx(0.5, abs=1e-4)
    assert mean_res["ci_low"] is not None and mean_res["ci_low"] > 0.4
    assert mean_res["p_value"] is not None and mean_res["p_value"] <= 0.01

    auc_res = paired_bootstrap_test(
        [0.95, 0.92, 0.90, 0.88, 0.10, 0.12, 0.15, 0.20],
        [0.40, 0.45, 0.50, 0.35, 0.60, 0.55, 0.50, 0.65],
        y_true=[1, 1, 1, 1, 0, 0, 0, 0],
        metric="roc_auc",
        n_boot=200,
        seed=42,
    )
    assert auc_res["observed_a"] == 1.0
    assert auc_res["delta"] is not None and auc_res["delta"] > 0.5
    assert auc_res["p_value"] is not None and auc_res["p_value"] <= 0.01
