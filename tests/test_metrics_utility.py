"""S6.6 metric additions: the official flagged-set size, tie handling, the fast scorer, Brier.

``prevalence_in_top_k`` must describe the organisers' flagged set: the same
size (``int(0.05 n)``, a floor) and the same treatment of ties (the official
random tie-breaking). So ``prevalence_top5 * n_flagged == tpr_at_5 * n_pos``.
``challenge_score_fast`` must return the official scorer's number bit for
bit. All vectors are synthetic and small.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.eval import metrics as M


def _untied(n: int, prevalence: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < prevalence).astype(float)
    y[: max(1, int(prevalence * n) // 2)] = 1.0
    s = rng.standard_normal(n) + 1.5 * y
    assert len(np.unique(s)) == n
    return y, s


# --- flagged-set size ------------------------------------------------------


@pytest.mark.parametrize("n", [1, 7, 19, 20, 21, 39, 40, 41, 99, 100, 101, 399, 1999, 2000, 2001, 16450, 73244])
def test_flagged_count_is_the_official_capacity(n):
    """Read the official ``capacity`` back out of its TPR: with every label
    positive and untied outputs, ``tp = capacity`` and ``tpr = capacity / n``."""
    tpr = M.challenge_score(np.ones(n), np.arange(n, dtype=float), num_permutations=1)
    assert round(tpr * n) == M.flagged_count(n)
    assert M.flagged_count(n) <= 0.05 * n + 1e-9  # a floor, never a ceiling


@pytest.mark.parametrize("fraction", [0.01, 0.03, 0.1, 0.25])
def test_flagged_count_other_fractions(fraction):
    for n in (13, 97, 1000, 4321):
        tpr = M.challenge_score(np.ones(n), np.arange(n, dtype=float), fraction_capacity=fraction,
                                num_permutations=1)
        assert round(tpr * n) == M.flagged_count(n, fraction)


# --- the identity the task asks for -----------------------------------------


@pytest.mark.parametrize("n,prev,seed", [(100, 0.1, 0), (999, 0.02, 1), (1000, 0.02, 2), (4001, 0.3, 3),
                                         (16450, 0.02, 4), (523, 0.5, 5)])
def test_prevalence_times_flagged_equals_tpr_times_npos_untied(n, prev, seed):
    y, s = _untied(n, prev, seed)
    k = M.flagged_count(n)
    p = M.prevalence_in_top_k(y, s)
    tpr = M.tpr_at_5(y, s, num_permutations=16)
    assert math.isclose(p * k, tpr * y.sum(), rel_tol=1e-12, abs_tol=1e-9)
    assert math.isclose(p * k, round(p * k), abs_tol=1e-9)  # untied: a whole number of positives


def test_identity_holds_with_mixed_ties_at_the_same_permutations():
    rng = np.random.default_rng(11)
    y = (rng.random(3000) < 0.05).astype(float)
    s = np.round(rng.standard_normal(3000) + y, 1)  # many ties, both classes
    assert M.ties_matter(y, s)
    k = M.flagged_count(3000)
    p = M.prevalence_in_top_k(y, s, num_permutations=300, seed=12345)
    tpr = M.challenge_score(y, s, num_permutations=300, seed=12345)
    assert math.isclose(p * k, tpr * y.sum(), rel_tol=1e-12)


def test_all_tied_scores_give_the_expected_precision_not_an_ordering_artefact():
    """The old ordering took the highest indices; with positives last it read 1.0."""
    y = np.concatenate([np.zeros(900), np.ones(100)])
    s = np.full(1000, 0.5)
    assert M.prevalence_in_top_k(y, s, num_permutations=2000) == pytest.approx(0.1, abs=0.02)
    assert M.number_needed_to_test(y, s, num_permutations=2000) == pytest.approx(10.0, rel=0.25)


def test_one_class_tie_at_the_cut_is_counted_directly(monkeypatch):
    """Twenty positives on top and 980 tied negatives: the flagged set is unique
    in its positives, so the official permutation loop is not needed."""
    y = np.concatenate([np.ones(20), np.zeros(980)])
    s = np.concatenate([np.full(20, 2.0), np.zeros(980)])
    assert not M.ties_matter(y, s)

    def boom(*a, **k):
        raise AssertionError("the official loop should not run for a one-class tie")

    monkeypatch.setattr(M, "challenge_score", boom)
    assert M.prevalence_in_top_k(y, s) == pytest.approx(20 / 50)
    assert M.number_needed_to_test(y, s) == pytest.approx(2.5)


def test_prevalence_nan_when_nothing_is_flagged():
    assert math.isnan(M.prevalence_in_top_k([0, 1, 0], [0.1, 0.9, 0.2]))


def test_prevalence_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        M.prevalence_in_top_k([0, 1], [0.1, 0.2, 0.3])


def test_nnt_from_prevalence():
    assert M.nnt_from_prevalence(0.25) == 4.0
    assert M.nnt_from_prevalence(0.0) == float("inf")
    assert math.isnan(M.nnt_from_prevalence(float("nan")))


# --- ties_matter and the fast scorer ----------------------------------------


def test_ties_matter_cases():
    y = np.array([1, 0, 0, 0] + [0] * 96, dtype=float)
    s = np.arange(100, dtype=float)[::-1]  # untied: record 0 is the top
    assert not M.ties_matter(y, s)
    s2 = s.copy()
    s2[4:8] = s2[4]  # a tie inside the top 5 that also crosses the cut, all negatives
    assert not M.ties_matter(y, s2)
    y3 = y.copy()
    y3[6] = 1.0  # now the crossing tie mixes the classes
    assert M.ties_matter(y3, s2)
    s4 = s.copy()
    s4[0:5] = 100.0  # the tie is the whole flagged set and ends at the cut: nothing straddles
    assert not M.ties_matter(y3, s4)
    assert M.ties_matter(y, np.where(np.arange(100) == 50, np.nan, s))
    assert not M.ties_matter(y[:10], s[:10])  # nothing is flagged (k = 0)


@pytest.mark.parametrize("kind", ["untied", "one_class_tie", "mixed_tie", "all_tied", "nan"])
def test_challenge_score_fast_is_the_official_number(kind):
    rng = np.random.default_rng(5)
    n = 2000
    y = (rng.random(n) < 0.03).astype(float)
    y[:10] = 1.0
    s = rng.standard_normal(n) + 2 * y
    if kind == "one_class_tie":
        order = np.argsort(-s)
        k = M.flagged_count(n)
        cut = order[k - 3: k + 3]
        y[cut] = 0.0
        s[cut] = s[order[k - 3]]
    elif kind == "mixed_tie":
        s = np.round(s, 1)
    elif kind == "all_tied":
        s = np.zeros(n)
    elif kind == "nan":
        s[17] = np.nan
    for perm in (16, 200):
        assert M.challenge_score_fast(y, s, num_permutations=perm) == M.challenge_score(y, s, num_permutations=perm)


# --- Brier score --------------------------------------------------------------


def test_brier_score_values():
    assert M.brier_score([0, 1, 1, 0], [0.0, 1.0, 1.0, 0.0]) == 0.0
    assert M.brier_score([0, 1], [0.5, 0.5]) == pytest.approx(0.25)
    assert M.brier_score([1, 1, 0], [0.9, 0.6, 0.2]) == pytest.approx((0.01 + 0.16 + 0.04) / 3)


def test_brier_score_rejects_logits_and_bad_shapes():
    with pytest.raises(ValueError, match="sigmoid"):
        M.brier_score([0, 1], [-2.0, 3.0])
    with pytest.raises(ValueError):
        M.brier_score([0, 1, 1], [0.1, 0.2])
    assert math.isnan(M.brier_score([], []))


def test_brier_of_a_calibrated_predictor_is_its_expected_variance():
    rng = np.random.default_rng(3)
    p = rng.random(50000)
    y = (rng.random(50000) < p).astype(float)
    assert M.brier_score(y, p) == pytest.approx(float(np.mean(p * (1 - p))), abs=0.005)
