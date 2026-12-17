"""S6.6 utility and calibration (``src/compass/utility.py``) on synthetic data.

Load-bearing checks:

* ``summarise_groups`` reproduces :func:`duration.summarise` exactly, and the
  ``S66_<frame>`` frames are the ``L2_<frame>`` frames: the same masks, seeds
  and bootstrap draws give the same TPR@5% and AUROC as
  :func:`duration.l2_sets`.
* Frame by frame, ``prevalence_top5 * n_flagged == tpr_at_5 * n_pos``.
* The prior-shift correction calibrates a score that is exact log-odds under
  a balanced prior.

Bootstrap and permutation counts are small for speed.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pandas as pd
import pytest

from src.compass import duration as D
from src.compass import utility as U
from src.eval import metrics as M

KW = dict(n_bootstrap=12, ci_permutations=4, point_permutations=20)


def synthetic_fold(n=12000, seed=0, *, tied=False):
    """One reporting fold with F2's structure: short CODE-15% records richer in positives."""
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.86, 0.02, 0.12])
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.34, 10.24], size=n, p=[0.6, 0.4]))
    label = np.where(source == "SaMi-Trop", 1,
                     np.where(source == "PTB-XL", 0, (rng.random(n) < np.where(duration < 8, 0.06, 0.02))))
    six = np.where(rng.random(n) < 0.7, 1.0, 0.0)
    six[source == "SaMi-Trop"] = np.nan
    normal_ecg = np.where(rng.random(n) < 0.4, 1.0, 0.0)
    score = rng.standard_normal(n) + 2.0 * label - 3.0
    if tied:
        score = np.round(score, 1)
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)], "source": source,
        "label": label.astype(float), "score": score, "near_normal_six": six, "normal_ecg": normal_ecg,
        "age_band": rng.choice(["<40", "40-60", ">60"], size=n), "sex": rng.choice(["Male", "Female"], size=n),
        "duration_s": duration, "outer_fold": 0,
    })


@pytest.fixture(scope="module")
def fold():
    return synthetic_fold()


def _long(df):
    return U.with_source_code(df[D.long_mask(df)].reset_index(drop=True))


# --- the construction is L2's ---------------------------------------------------


@pytest.mark.parametrize("tied", [False, True])
def test_summarise_groups_reproduces_duration_summarise(tied):
    long = _long(synthetic_fold(seed=1, tied=tied))
    specs = U.frame_specs(long)
    pm, nm, strata, _ = specs["all"]
    assert strata == U.SOURCE_CODE
    cons = D.construct(long, pm, nm, neg_strata=strata)
    ref = D.summarise(long, cons, "n", frame_seed=7, seed=3, **KW)
    by_name = D.summarise(long, D.construct(long, pm, nm, neg_strata="source"), "n", frame_seed=7, seed=3, **KW)
    assert [(r.value, r.ci_low, r.ci_high) for r in ref] == [(r.value, r.ci_low, r.ci_high) for r in by_name]
    groups = [U.metric_group(m, KW["point_permutations"], KW["ci_permutations"]) for m in D.METRICS]
    got = U.summarise_groups(long, cons, "n", frame_seed=7, groups=groups, n_bootstrap=KW["n_bootstrap"], seed=3)
    for r in ref:
        g = got[r.metric]
        assert (g.value, g.ci_low, g.ci_high, g.n_pos, g.n_total) == (r.value, r.ci_low, r.ci_high, r.n_pos, r.n_total)


def test_s66_frames_are_the_l2_frames(fold):
    """Same masks, frame seed and bootstrap seed as duration.l2_sets: identical TPR@5% and AUROC."""
    seed = 2
    l2 = D.l2_sets(fold, seed=seed, **KW)
    long = _long(fold)
    specs = U.frame_specs(long)
    assert set(specs) == set(U.FRAMES)
    for frame, l2_name in U.FRAMES.items():
        pm, nm, strata, _ = specs[frame]
        cons = D.construct(long, pm, nm, neg_strata=strata)
        groups = [U.metric_group(m, KW["point_permutations"], KW["ci_permutations"]) for m in D.METRICS]
        got = U.summarise_groups(long, cons, "n", frame_seed=D.set_seed(seed, l2_name), groups=groups,
                                 n_bootstrap=KW["n_bootstrap"], seed=seed)
        for r in l2[l2_name]:
            assert (got[r.metric].value, got[r.metric].ci_low, got[r.metric].ci_high) == (r.value, r.ci_low, r.ci_high)


def test_prevalence_identity_on_every_point_frame(fold):
    long = _long(fold)
    for frame, l2_name in U.FRAMES.items():
        pm, nm, strata, _ = U.frame_specs(long)[frame]
        cons = D.construct(long, pm, nm, neg_strata=strata)
        for idx in cons.point_frames(D.set_seed(0, l2_name)):
            y, s = long["label"].to_numpy()[idx], long["score"].to_numpy()[idx]
            k = M.flagged_count(len(y))
            assert math.isclose(M.prevalence_in_top_k(y, s) * k, M.tpr_at_5(y, s, num_permutations=8) * y.sum(),
                                rel_tol=1e-12)
            assert y.mean() == pytest.approx(0.02, abs=1e-12)


# --- rows -------------------------------------------------------------------------


def test_utility_sets_rows(fold):
    out, skipped = U.utility_sets(fold, pi_train=0.5, pi_train_how="balanced", seed=0, **KW)
    assert skipped == []
    for frame in U.FRAMES:
        assert [r.metric for r in out[f"S66_{frame}"]] == ["prevalence_top5", "nnt"]
        assert [r.metric for r in out[f"S66_{frame}_raw"]] == ["ece", "brier"]
        assert [r.metric for r in out[f"S66_{frame}_prior"]] == ["ece", "brier"]
    for rows in out.values():
        for r in rows:
            assert r.ci_low <= r.value <= r.ci_high
            assert r.n_total == 50 * r.n_pos
    prev, nnt = out["S66_all"]
    assert 0 < prev.value <= 0.4 + 1e-12
    assert nnt.value >= 1 / prev.value - 1e-9  # mean of 1/p over frames >= 1/mean(p)
    note = out["S66_all_prior"][0].notes
    assert "pi_train=0.5" in note and f"shift={U.prior_shift(0.02, 0.5):.4f}" in note and "L2_all" in note
    assert "sigmoid(logit)" in out["S66_all_raw"][0].notes


def test_prior_correction_calibrates_balanced_log_odds():
    """Scores that are exact log-likelihood ratios (a balanced-prior logit) are
    calibrated at 2% only after the shift."""
    rng = np.random.default_rng(4)
    n = 60000
    label = (rng.random(n) < 0.02).astype(float)
    x = rng.standard_normal(n) + 2.0 * label
    llr = 2.0 * x - 2.0  # log N(x; 2, 1) - log N(x; 0, 1)
    df = pd.DataFrame({"record": [f"r{i}" for i in range(n)], "source": "CODE-15%", "label": label, "score": llr,
                       "duration_s": 10.24, "near_normal_six": 1.0, "normal_ecg": 1.0})
    out, _ = U.utility_sets(df, pi_train=0.5, seed=0, frames=("all",), **KW)
    raw = {r.metric: r.value for r in out["S66_all_raw"]}
    prior = {r.metric: r.value for r in out["S66_all_prior"]}
    assert prior["ece"] < 0.01 < raw["ece"]
    assert prior["brier"] < raw["brier"]


def test_no_prior_rows_without_pi_train(fold):
    out, skipped = U.utility_sets(fold, pi_train=None, pi_train_how="focal loss", seed=0, frames=("all",), **KW)
    assert set(out) == {"S66_all", "S66_all_raw"}
    assert skipped == [{"eval_set": "S66_*_prior", "reason": "effective training prevalence unclear: focal loss"}]


def test_frames_below_min_positives_are_skipped():
    df = synthetic_fold(n=3000, seed=5)
    long = D.long_mask(df)
    keep = ~(long & (df["label"] == 1) & (df["normal_ecg"] == 1.0)).to_numpy()
    keep[np.flatnonzero(~keep)[:3]] = True  # three near-normal positives left
    out, skipped = U.utility_sets(df[keep].reset_index(drop=True), pi_train=0.5, seed=0, **KW)
    assert "S66_P2n_near_normal" not in out and "S66_all" in out
    skip = next(s for s in skipped if s["eval_set"] == "S66_P2n_near_normal")
    assert skip["n_pos"] == 3 and "min_positives=5" in skip["reason"]


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="duration_s"):
        U.utility_sets(pd.DataFrame({"record": [], "source": [], "label": [], "score": []}), pi_train=0.5)


# --- pieces -------------------------------------------------------------------------


def test_prior_shift_and_probabilities():
    assert U.prior_shift(0.02, 0.5) == pytest.approx(math.log(0.02 / 0.98))
    assert U.prior_shift(0.3, 0.3) == 0.0
    with pytest.raises(ValueError):
        U.prior_shift(0.02, 1.0)
    p = U.probabilities([-800.0, 0.0, 800.0])
    assert p.tolist() == [0.0, 0.5, 1.0]
    assert U.probabilities([0.0], shift=U.logit(0.2))[0] == pytest.approx(0.2)


def test_interval_keeps_infinite_nnt():
    reps = np.concatenate([np.linspace(2.0, 4.0, 990), np.full(10, np.inf)])
    lo, hi, note = U._interval(reps, 3.0, unbounded=True)
    assert np.isfinite(hi) and hi > 3.9 and "10 of 1000" in note
    lo, hi, note = U._interval(np.concatenate([np.linspace(2, 4, 900), np.full(100, np.inf)]), 3.0, unbounded=True)
    assert math.isnan(lo) and math.isnan(hi) and "unbounded" in note
    lo, hi, note = U._interval(np.array([1.0, np.inf, np.nan, 2.0]), 1.5, unbounded=False)
    assert (lo, hi) == pytest.approx((1.025, 1.975)) and note is None
    lo, hi, note = U._interval(np.array([1.0, 1.0, 1.0]), 2.0, unbounded=False)
    assert (lo, hi) == (1.0, 2.0) and "extended" in note


def test_group_prefix_and_error_to_nan(fold):
    g = U.calibration_group(0.0).prefixed("raw")
    assert g.names == ("raw:ece", "raw:brier")
    assert set(g.point(np.array([0.0, 1.0]), np.array([-1.0, 1.0]))) == {"raw:ece", "raw:brier"}
    with pytest.raises(ValueError):
        U.metric_group("f1", 10, 2)

    def bad(y, s):
        raise ValueError("replicate failed")

    long = _long(fold)
    pm, nm, strata, _ = U.frame_specs(long)["all"]
    cons = D.construct(long, pm, nm, neg_strata=strata)
    flaky = U.Group(("x",), lambda y, s: {"x": 1.0}, bad)
    out = U.summarise_groups(long, cons, "n", frame_seed=0, groups=[flaky, U.metric_group("auroc", 1, 1)],
                             n_bootstrap=5, seed=0)
    assert out["x"].value == 1.0 and math.isnan(out["x"].ci_low) and math.isnan(out["x"].ci_high)
    assert np.isfinite(out["auroc"].ci_low)  # one failing group does not blank the others


def test_effective_training_prevalence(tmp_path):
    etp = U.effective_training_prevalence
    assert etp({"head": {"balanced": True}}, {})[0] == 0.5
    assert etp({"head": {}}, {})[0] == 0.5  # HeadConfig defaults: balanced, bce
    assert etp({"head": {"balanced": False, "loss": "bce_pos_weight"}}, {})[0] == 0.5
    assert etp({"head": {"balanced": False}}, {"n_train": 1000, "n_train_pos": 30})[0] == pytest.approx(0.03)
    pi, why = etp({"head": {"balanced": True, "loss": "focal"}}, {})
    assert pi is None and "focal" in why
    assert etp({"cnn": {"pos_weight": None, "neg_per_epoch": None}}, {"n_train": 200, "n_train_pos": 7})[0] == 0.035
    assert etp({"cnn": {"pos_weight": 5.0, "neg_per_epoch": None}}, {"n_train": 200, "n_train_pos": 7})[0] is None
    assert etp({"cnn": {"pos_weight": None, "neg_per_epoch": None}}, {})[0] is None
    assert etp({"baseline": {"name": "demographics"}}, {})[0] == 0.5
    assert etp({"baseline": {"name": "classical_gbm"}}, {})[0] is None
    assert etp({}, {})[0] is None

    import joblib
    from sklearn.linear_model import LogisticRegression

    joblib.dump({"clf": LogisticRegression()}, tmp_path / "model.pkl")
    pi, why = etp({"baseline": {"name": "demographics"}}, {}, tmp_path)
    assert pi is None and "class_weight=None" in why
    joblib.dump({"clf": LogisticRegression(class_weight="balanced")}, tmp_path / "model.pkl")
    pi, why = etp({"baseline": {"name": "demographics"}}, {}, tmp_path)
    assert pi == 0.5 and "checked on model.pkl" in why


def test_eval_set_names():
    assert U.eval_set_name("all") == "S66_all"
    assert U.eval_set_name("P2n_near_normal", U.PRIOR) == "S66_P2n_near_normal_prior"
    assert U.is_utility_set("S66_all_raw") and not U.is_utility_set("L2_all")


def test_source_codes_keep_the_sorted_source_order():
    df = pd.DataFrame({"source": ["PTB-XL", "CODE-15%", "SaMi-Trop", "CODE-15%"]})
    out = U.with_source_code(df)
    assert out[U.SOURCE_CODE].tolist() == [1, 0, 2, 0]  # np.unique order of the strings
    assert U.SOURCE_CODE not in df.columns  # the input is not modified
    assert U.strata_label(U.SOURCE_CODE) == "source" and U.strata_label(None) is None
