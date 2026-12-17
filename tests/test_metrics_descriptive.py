"""S9 descriptive statistics in src/eval/metrics.py: count, share, mean, sd,
median, quantile, their registry names, and the one-sample bootstrap.

These numbers describe the corpora in the paper (ages, durations, label
shares), so the missing-value policy and the boolean semantics of ``count``
are pinned here rather than left to the docstring.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.eval import metrics as M


def test_reference_values_match_numpy():
    x = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0])
    assert M.count(x) == 8
    assert M.mean(x) == pytest.approx(np.mean(x))
    assert M.sd(x) == pytest.approx(np.std(x, ddof=1))
    assert M.sd(x, ddof=0) == pytest.approx(np.std(x))
    assert M.median(x) == pytest.approx(np.median(x))
    for q in (0.0, 0.025, 0.25, 0.5, 0.75, 0.975, 1.0):
        assert M.quantile(x, q) == pytest.approx(np.quantile(x, q))
    assert M.quantile(x, 0.5) == M.median(x)


def test_missing_values_are_dropped_not_imputed():
    x = [1.0, np.nan, 3.0, None]
    assert M.count(x) == 2
    assert M.mean(x) == pytest.approx(2.0)
    assert M.median(x) == pytest.approx(2.0)
    s = pd.Series([1.0, None, 3.0, 5.0], dtype="Float64")  # pandas nullable float with <NA>
    assert M.count(s) == 3
    assert M.mean(s) == pytest.approx(3.0)
    assert M.sd(s) == pytest.approx(2.0)


def test_empty_and_degenerate_inputs_give_nan():
    for fn in (M.mean, M.median, M.share, M.sd):
        assert math.isnan(fn([]))
        assert math.isnan(fn([np.nan, None]))
    assert math.isnan(M.sd([7.0]))  # one value has no sample SD
    assert math.isnan(M.quantile([], 0.5))
    assert M.count([]) == 0


def test_count_counts_true_entries_of_a_boolean_and_present_entries_otherwise():
    labels = np.array([0, 1, 1, 0, 0])
    assert M.count(labels) == 5  # an int 0/1 column is not boolean: labelled records
    assert M.count(labels == 1) == 2  # a boolean mask: positives
    assert M.count(pd.Series([True, False, None], dtype="boolean")) == 1
    assert M.count(np.array([True, None, False], dtype=object)) == 1
    mask = np.array([True, False, True, True])
    assert M.count(mask) == M.share(mask) * len(mask)


def test_share_is_a_proportion_of_an_indicator():
    assert M.share([True, False, False, True]) == pytest.approx(0.5)
    assert M.share([1, 0, 0, 0]) == pytest.approx(0.25)
    assert M.share(pd.Series([True, None, False], dtype="boolean")) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="indicator"):
        M.share([0.2, 0.8])


def test_strings_raise_with_a_hint():
    sex = pd.Series(["Male", "Female", "Female"])
    with pytest.raises(ValueError, match="Compare first"):
        M.mean(sex)
    assert M.share(sex == "Female") == pytest.approx(2 / 3)


def test_quantile_rejects_out_of_range_q():
    with pytest.raises(ValueError):
        M.quantile([1, 2, 3], 1.5)
    with pytest.raises(ValueError):
        M.quantile_metric_name(-0.1)


@pytest.mark.parametrize("q,name", [(0.25, "q25"), (0.5, "q50"), (0.025, "q2.5"), (0.975, "q97.5"),
                                    (0.05, "q5"), (0.0, "q0"), (1.0, "q100")])
def test_quantile_names_round_trip(q, name):
    assert M.quantile_metric_name(q) == name
    x = np.arange(101.0)
    assert M.descriptive_metric(name)(x) == pytest.approx(np.quantile(x, q))


def test_descriptive_registry_names():
    for name in ("count", "share", "mean", "sd", "median", "q25"):
        assert M.is_descriptive_metric(name)
    for name in ("auroc", "q101", "quantile", "p25", "Mean"):
        assert not M.is_descriptive_metric(name)
    with pytest.raises(KeyError):
        M.descriptive_metric("auroc")
    assert set(M.DESCRIPTIVE) <= set(M.__all__)
    for fn in ("count", "share", "mean", "sd", "median", "quantile", "bootstrap_stat"):
        assert fn in M.__all__


def test_existing_metrics_unchanged():
    """The additions must not disturb the Challenge path (rule 7)."""
    y = [0, 0, 1, 1]
    assert M.auroc(y, [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.challenge_score([0] * 19 + [1], list(range(20))) == 1.0


def test_bootstrap_stat_record_level_covers_the_truth():
    rng = np.random.default_rng(0)
    x = rng.normal(50.0, 10.0, size=2000)
    iv = M.bootstrap_stat(M.mean, x, n_bootstrap=300, seed=1)
    assert iv.ci_low < iv.value < iv.ci_high
    assert iv.value == pytest.approx(M.mean(x))
    se = np.std(x, ddof=1) / math.sqrt(x.size)
    assert (iv.ci_high - iv.ci_low) == pytest.approx(2 * 1.96 * se, rel=0.25)
    again = M.bootstrap_stat(M.mean, x, n_bootstrap=300, seed=1)
    assert (again.ci_low, again.ci_high) == (iv.ci_low, iv.ci_high)  # deterministic in the seed


def test_bootstrap_stat_cluster_level_is_wider_for_clustered_data():
    """Ten records per patient with a shared patient effect: resampling records
    ignores the clustering and gives a too-narrow interval."""
    rng = np.random.default_rng(3)
    patients = np.repeat(np.arange(200), 10)
    x = rng.normal(0, 1, 200)[patients] + rng.normal(0, 0.1, patients.size)
    rec = M.bootstrap_stat(M.mean, x, n_bootstrap=300, seed=0)
    clu = M.bootstrap_stat(M.mean, x, groups=patients, n_bootstrap=300, seed=0)
    assert clu.value == rec.value
    assert (clu.ci_high - clu.ci_low) > 2.0 * (rec.ci_high - rec.ci_low)


def test_bootstrap_stat_drops_missing_with_their_groups_and_handles_share():
    x = pd.Series([True, False, None, True, True, False], dtype="boolean")
    groups = ["a", "a", "b", "c", "c", "d"]
    iv = M.bootstrap_stat(M.share, x, groups=groups, n_bootstrap=200, seed=0)
    assert iv.value == pytest.approx(0.6)
    assert 0.0 <= iv.ci_low <= iv.ci_high <= 1.0
    with pytest.raises(ValueError, match="groups"):
        M.bootstrap_stat(M.mean, [1.0, 2.0], groups=["a"], n_bootstrap=10)


def test_bootstrap_stat_without_replicates_or_data():
    iv = M.bootstrap_stat(M.median, [1.0, 2.0, 3.0], n_bootstrap=0)
    assert iv.value == 2.0 and math.isnan(iv.ci_low) and math.isnan(iv.ci_high)
    iv = M.bootstrap_stat(M.mean, [np.nan], n_bootstrap=10)
    assert math.isnan(iv.value)


def test_cluster_fast_path_equals_the_general_path():
    """mean/share take an O(groups) shortcut; a wrapper forces the general
    expand-and-gather path on the same draws, so the intervals must agree."""
    rng = np.random.default_rng(7)
    groups = rng.integers(0, 300, 2000).astype(str)
    x = rng.normal(size=2000)
    ind = rng.random(2000) < 0.3
    fast = M.bootstrap_stat(M.mean, x, groups=groups, n_bootstrap=200, seed=4)
    slow = M.bootstrap_stat(lambda a: M.mean(a), x, groups=groups, n_bootstrap=200, seed=4)
    assert (fast.ci_low, fast.ci_high) == pytest.approx((slow.ci_low, slow.ci_high), abs=1e-12)
    fast = M.bootstrap_stat(M.share, ind, groups=groups, n_bootstrap=200, seed=4)
    slow = M.bootstrap_stat(lambda a: M.share(a), ind, groups=groups, n_bootstrap=200, seed=4)
    assert (fast.ci_low, fast.ci_high) == pytest.approx((slow.ci_low, slow.ci_high), abs=1e-12)
    with pytest.raises(ValueError, match="indicator"):
        M.bootstrap_stat(M.share, x, groups=groups, n_bootstrap=5)
