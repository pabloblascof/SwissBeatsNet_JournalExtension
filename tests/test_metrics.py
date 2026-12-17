"""S0.3 acceptance tests.

Two of these are load-bearing rather than routine:

``test_patched_helper_auc_is_broken`` pins the defect that motivates the whole
module. If someone repairs ``helper_code_patched.py`` it will fail, and that is
the point -- the patched file is what the submitted container ran, so changing
it changes the anchor's provenance and must be a recorded decision, not a
drive-by fix.

``test_challenge_score_matches_official_*`` discharges project rule 7. The
Challenge score is asserted equal to the organisers' implementation on fixed
synthetic vectors including the all-tied case, rather than reimplemented.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.eval import metrics as M
from src.eval.metrics import _load_isolated, PATCHED_HELPER

patched = _load_isolated(PATCHED_HELPER, "_sbn_patched_helper_for_test")


# --- provenance: the reason this module exists ----------------------------


def test_patched_helper_auc_is_broken():
    """Pins the defect. See the module docstring before 'fixing' this."""
    assert patched.compute_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == (0, 0)


def test_our_auc_is_not_the_zero_stub():
    assert M.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.auprc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0


def test_provenance_assertion_runs_at_import():
    M.assert_metric_provenance()  # must not raise


def test_auroc_of_a_coin_flip_is_about_half():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 4000)
    scores = rng.random(4000)
    assert M.auroc(labels, scores) == pytest.approx(0.5, abs=0.03)


# --- rule 7: equality with the official implementation --------------------


def _fixed_vectors():
    rng = np.random.default_rng(7)
    n = 400
    labels = (rng.random(n) < 0.02).astype(float)  # ~2% prevalence
    labels[:8] = 1.0  # guarantee positives at this size
    return [
        ("separable", labels, labels * 0.9 + rng.random(n) * 0.05),
        ("random", labels, rng.random(n)),
        ("all_tied", labels, np.full(n, 0.5)),
        ("two_values", labels, np.where(rng.random(n) < 0.5, 0.2, 0.8)),
        ("inverted", labels, 1.0 - labels),
    ]


@pytest.mark.parametrize("name,labels,outputs", _fixed_vectors(), ids=lambda x: x if isinstance(x, str) else "")
def test_challenge_score_matches_official_helper(name, labels, outputs):
    """The patched argsort tweak must not change the number."""
    ours = M.challenge_score(labels, outputs, num_permutations=200, seed=12345)
    theirs = patched.compute_challenge_score(
        labels, outputs, num_permutations=200, seed=12345
    )
    assert ours == pytest.approx(theirs, abs=1e-12)


def test_all_tied_scores_give_the_expected_fraction():
    """With every score identical, TPR@5% is the capacity fraction in expectation.

    This is the tie-breaking case project rule 7 names explicitly.
    """
    labels = np.zeros(1000)
    labels[:100] = 1.0
    score = M.challenge_score(labels, np.full(1000, 0.5), num_permutations=2000)
    assert score == pytest.approx(0.05, abs=0.02)


def test_perfect_ranker_at_2_percent_scores_one():
    """PLAN.md S1.1: at 2% prevalence a near-perfect ranker scores ~1.0."""
    labels = np.zeros(1000)
    labels[:20] = 1.0
    assert M.challenge_score(labels, labels, num_permutations=200) == pytest.approx(1.0)


def test_tpr_at_5_is_the_challenge_score():
    assert M.tpr_at_5 is M.challenge_score


# --- derived metrics -------------------------------------------------------


def test_delta_tpr_is_positive_when_corruption_degrades():
    labels = np.zeros(1000)
    labels[:20] = 1.0
    rng = np.random.default_rng(1)
    delta = M.delta_tpr_at_5(labels, labels, rng.random(1000), num_permutations=200)
    assert delta > 0.5


def test_prevalence_in_top_k_and_nnt_are_reciprocal():
    labels = np.zeros(1000)
    labels[:20] = 1.0
    prev = M.prevalence_in_top_k(labels, labels)
    assert prev == pytest.approx(0.4)          # 20 positives in a top-50
    assert M.number_needed_to_test(labels, labels) == pytest.approx(1 / 0.4)


def test_nnt_is_infinite_when_nothing_is_found():
    labels = np.concatenate([np.zeros(980), np.ones(20)])
    scores = np.concatenate([np.ones(980), np.zeros(20)])  # perfectly wrong
    assert M.number_needed_to_test(labels, scores) == float("inf")


def test_ece_is_zero_for_a_perfectly_calibrated_predictor():
    rng = np.random.default_rng(3)
    probs = rng.random(20000)
    labels = (rng.random(20000) < probs).astype(float)
    assert M.expected_calibration_error(labels, probs) < 0.02


def test_ece_rejects_logits():
    """The anchor writes logits into its probability column (S0.5)."""
    with pytest.raises(ValueError, match="sigmoid"):
        M.expected_calibration_error([0, 1], [-2.0, 3.0])


# --- uncertainty -----------------------------------------------------------


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(5)
    labels = (rng.random(2000) < 0.02).astype(float)
    scores = labels * 0.5 + rng.random(2000)
    ci = M.bootstrap_ci(M.auroc, labels, scores, n_bootstrap=200)
    assert ci.ci_low <= ci.value <= ci.ci_high
    assert ci.n_bootstrap == 200


def test_bootstrap_is_reproducible_given_a_seed():
    rng = np.random.default_rng(6)
    labels = (rng.random(500) < 0.05).astype(float)
    scores = rng.random(500)
    a = M.bootstrap_ci(M.auroc, labels, scores, n_bootstrap=100, seed=42)
    b = M.bootstrap_ci(M.auroc, labels, scores, n_bootstrap=100, seed=42)
    assert (a.ci_low, a.ci_high) == (b.ci_low, b.ci_high)


def test_stratified_bootstrap_preserves_the_positive_count():
    """Unstratified resampling at 2% prevalence can drop the positives entirely,
    widening the interval for a reason unrelated to the model."""
    rng = np.random.default_rng(8)
    labels = np.zeros(300)
    labels[:6] = 1.0
    scores = rng.random(300)
    strat = M.bootstrap_ci(M.auroc, labels, scores, n_bootstrap=300, seed=1)
    plain = M.bootstrap_ci(
        M.auroc, labels, scores, n_bootstrap=300, seed=1, stratified=False
    )
    assert (strat.ci_high - strat.ci_low) <= (plain.ci_high - plain.ci_low)


def test_bootstrap_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        M.bootstrap_ci(M.auroc, [0, 1], [0.1])


def test_registry_fields_round_trip():
    ci = M.Interval(0.213, 0.181, 0.247, 1000)
    assert ci.as_registry_fields() == {
        "value": 0.213,
        "ci_low": 0.181,
        "ci_high": 0.247,
    }


# --- P5 worst-group --------------------------------------------------------


def test_worst_group_picks_the_worst_and_reports_all():
    labels = np.zeros(2000)
    labels[:50] = 1.0          # 50 positives in group a
    labels[1000:1050] = 1.0    # 50 positives in group b
    groups = np.array(["a"] * 1000 + ["b"] * 1000)
    scores = labels.copy()     # group a is ranked perfectly
    scores[1000:] = np.random.default_rng(0).random(1000)  # group b is noise
    worst, which, per_group = M.worst_group(labels, scores, groups)
    assert set(per_group) == {"a", "b"}
    assert which == "b"                       # the noisy group must be worst
    assert worst == min(per_group.values())


def test_worst_group_excludes_thin_groups():
    """A group with one positive scores 0 or 1 and would dominate rule-6
    selection for no reason."""
    labels = np.zeros(1200)
    labels[:100] = 1.0          # group a: 100 positives
    labels[1100] = 1.0          # group c: exactly 1 positive
    groups = np.array(["a"] * 1000 + ["c"] * 200)
    scores = np.random.default_rng(2).random(1200)
    _, _, per_group = M.worst_group(labels, scores, groups, min_positives=5)
    assert "a" in per_group
    assert "c" not in per_group


def test_worst_group_returns_nan_when_every_group_is_thin():
    labels = np.zeros(100)
    labels[0] = 1.0
    worst, which, per_group = M.worst_group(labels, np.zeros(100), np.zeros(100))
    assert np.isnan(worst) and which is None and per_group == {}


# --- paired comparison -----------------------------------------------------


def test_paired_difference_excludes_zero_for_a_consistent_gap():
    a = np.array([0.42, 0.45, 0.41, 0.44, 0.43])
    b = np.array([0.31, 0.33, 0.30, 0.34, 0.32])
    d = M.paired_difference(a, b, n_bootstrap=500)
    assert d.value == pytest.approx(0.111, abs=0.01)
    assert d.ci_low > 0


def test_paired_difference_includes_zero_for_noise():
    rng = np.random.default_rng(11)
    a = rng.normal(0.4, 0.05, 12)
    b = rng.normal(0.4, 0.05, 12)
    d = M.paired_difference(a, b, n_bootstrap=500)
    assert d.ci_low < 0 < d.ci_high


def test_paired_difference_rejects_unpaired_inputs():
    with pytest.raises(ValueError, match="unpaired"):
        M.paired_difference([1, 2, 3], [1, 2])


# --- S1.5: the probe metric ------------------------------------------------


def test_balanced_accuracy_is_mean_per_class_recall():
    labels = np.array(["a", "a", "a", "b"])
    preds = np.array(["a", "a", "b", "b"])
    # recall(a) = 2/3, recall(b) = 1 -> mean 5/6
    assert M.balanced_accuracy(labels, preds) == pytest.approx(5 / 6)


def test_balanced_accuracy_majority_guess_is_chance():
    labels = np.array([0] * 95 + [1] * 5)
    preds = np.zeros(100, dtype=int)
    assert M.balanced_accuracy(labels, preds) == pytest.approx(0.5)
