"""S9.phenotype: weighted AUROC, the fold-clustered interval, the mixture identity and the per-run statistics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.compass import phenotype_matched as PM
from src.eval import metrics as M


# --------------------------------------------------------------------------- metrics


def test_weighted_auroc_equals_official_auroc_with_ties():
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.2).astype(float)
    s = np.round(rng.normal(y, 1.0), 1)  # rounding forces many ties
    assert M.weighted_auroc(y, s) == pytest.approx(M.auroc(y, s), abs=1e-12)


def test_weighted_auroc_integer_weights_equal_repeated_records():
    rng = np.random.default_rng(1)
    y = (rng.random(200) < 0.3).astype(float)
    s = np.round(rng.normal(y, 1.0), 1)
    w = rng.integers(0, 4, 200)
    w[np.flatnonzero(y == 1)[0]] = 1
    w[np.flatnonzero(y == 0)[0]] = 1
    rep = np.repeat(np.arange(200), w)
    assert M.weighted_auroc(y, s, w) == pytest.approx(M.auroc(y[rep], s[rep]), abs=1e-12)


def test_weighted_auroc_single_class_raises():
    with pytest.raises(ValueError):
        M.weighted_auroc([1, 1, 0], [0.1, 0.2, 0.3], [1, 1, 0])


def test_delta_auroc():
    y, s = np.array([0, 0, 1, 1.0]), np.array([0.1, 0.4, 0.35, 0.8])
    assert M.delta_auroc(y, s, y, -s) == pytest.approx(M.auroc(y, s) - M.auroc(y, -s))


def test_fold_clustered_interval_matches_readout_and_nadeau_bengio():
    from scripts.experiments.s4c_readout import clustered

    per_fold = {0: 0.30, 1: 0.25, 2: 0.33, 3: 0.28, 4: 0.27}
    c = M.fold_clustered_interval(per_fold, test_train_ratio=0.25)
    ref = clustered(per_fold)
    assert c["mean"] == pytest.approx(ref["mean"]) and c["n_folds"] == 5
    assert [c["ci_low"], c["ci_high"]] == pytest.approx(ref["ci95"])
    ratio = (c["nb_ci_high"] - c["mean"]) / (c["ci_high"] - c["mean"])
    assert ratio == pytest.approx(math.sqrt((1 / 5 + 0.25) / (1 / 5)))
    one = M.fold_clustered_interval([0.3])
    assert one["ci_low"] is None and one["mean"] == 0.3
    assert M.fold_clustered_interval([0.1, 0.2])["nb_ci_low"] is None  # no ratio, no corrected interval


# --------------------------------------------------------------------------- compass


def _frame(seed: int = 0, n_neg: int = 3000, n_pos: int = 120) -> pd.DataFrame:
    """A synthetic fold: long and short CODE-15% records, a PTB-XL negative, patients with several records."""
    rng = np.random.default_rng(seed)
    n = n_neg + n_pos
    label = np.r_[np.zeros(n_neg), np.ones(n_pos)]
    six = (rng.random(n) < np.where(label == 1, 0.3, 0.1)).astype(float)  # 0 = abnormal under near_normal_six
    near_normal_six = 1.0 - six
    near_normal_six[rng.random(n) < 0.02] = np.nan
    normal_ecg = np.where(six == 1, 0.0, (rng.random(n) < 0.6).astype(float))
    age = rng.uniform(20, 85, n)
    score = rng.normal(0, 1, n) + 1.2 * label + 0.8 * six + 0.01 * (age - 50)
    patient = np.r_[np.arange(n_neg) // 2, 10**6 + np.arange(n_pos) // 3]
    df = pd.DataFrame(dict(record=np.arange(n), patient_key=patient.astype(str), source="CODE-15%", label=label,
                           score=score, duration_s=np.where(rng.random(n) < 0.8, 10.2, 7.3),
                           near_normal_six=near_normal_six, normal_ecg=normal_ecg, age=age))
    for lab in PM.SIX_LABELS:
        df[lab] = np.where(six == 1, (rng.random(n) < 0.4).astype(float), 0.0)
    df.loc[0, "source"] = "PTB-XL"
    return df


def test_long_code_frame_keeps_long_code_records_only():
    df = _frame()
    f = PM.long_code_frame(df)
    assert (f["source"] == "CODE-15%").all() and (f["duration_s"] >= 8).all()
    assert len(f) == int(((df["source"] == "CODE-15%") & (df["duration_s"] >= 8)).sum())


def test_mixture_identity_holds_and_mixture_auroc():
    f = PM.long_code_frame(_frame())
    masks = PM.strata(f)
    assert abs(PM.identity_residual(f, masks, "pos_six_known", ("pos_abn_six", "pos_nn_six"))) < 1e-12
    w = np.random.default_rng(3).integers(0, 3, len(f)).astype(float)
    w[masks["neg_all"]] = np.maximum(w[masks["neg_all"]], 1)
    assert abs(PM.identity_residual(f, masks, "pos_six_known", ("pos_abn_six", "pos_nn_six"), weights=w)) < 1e-12
    assert PM.mixture_auroc((0.9, 0.7), 0.25) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        PM.mixture_auroc((0.9, 0.7), 1.5)


def test_statistics_points_are_official_auroc_on_the_strata():
    df = _frame()
    st = PM.statistics(df, n_bootstrap=30, seed=0)
    f = PM.long_code_frame(df)
    m = PM.strata(f)
    s, y = f["score"].to_numpy(), f["label"].to_numpy()

    def auc(p, n):
        k = m[p] | m[n]
        return M.auroc(y[k], s[k])

    assert st.point["matched_abn_six"] == pytest.approx(auc("pos_abn_six", "neg_abn_six"))
    assert st.point["pool_nn_ecg"] == pytest.approx(auc("pos_nn_ecg", "neg_all"))
    assert st.point["gap_matched_six"] == pytest.approx(st.point["matched_abn_six"] - st.point["matched_nn_six"])
    w = PM.ELSA_CARDIOMYOPATHY_SHARE
    assert st.point["elsa_pred_six"] == pytest.approx(w * st.point["pool_abn_six"] + (1 - w) * st.point["pool_nn_six"])
    assert abs(st.identity["six"]) < 1e-12 and abs(st.identity["ecg"]) < 1e-12
    assert st.replicates.shape == (30, len(st.keys))
    lo, hi = st.interval("pool_abn_six")
    assert lo <= hi and np.isfinite(lo)
    # the synthetic score adds a phenotype term, so the pooled gap exceeds the matched one
    assert st.point["gap_pool_six"] > st.point["gap_matched_six"]


def test_statistics_small_stratum_is_nan_not_reported():
    df = _frame(n_pos=12)
    st = PM.statistics(df, n_bootstrap=5, min_positives=50)
    assert all(math.isnan(v) for v in st.point.values())


def test_composition_indicators():
    df = _frame()
    comp = PM.composition(df, "pos_abn_six")
    n = int(PM.strata(PM.long_code_frame(df))["pos_abn_six"].sum())
    assert set(comp) == set(PM.SIX_LABELS) and all(len(v) == n for v in comp.values())
