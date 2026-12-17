"""Tests for the S9.flaws analysis scripts (R13): leaderboard arithmetic, corpus facts, duplicates, selection."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from scripts.experiments import s9_flaws_data as FD
from scripts.experiments import s9_flaws_duplicates as DU
from scripts.experiments import s9_flaws_leaderboard as LB
from scripts.experiments import s9_flaws_near_duplicates as ND
from scripts.experiments import s9_flaws_selection as SE
from src.eval import metrics as M


# ---------------------------------------------------------------- leaderboard

def test_budget_matches_the_official_floor():
    assert LB.budget(13720) == 686
    assert LB.budget(13739) == 686          # 686.95 floored, as compute_challenge_score
    assert LB.budget(37779) == 1888
    assert LB.budget(53444) == 2672


def test_budget_agrees_with_the_official_scorer_capacity():
    # a ranking with every positive on top: TPR = min(1, capacity / n_pos)
    n, n_pos = 13739, 900
    y = np.r_[np.ones(n_pos), np.zeros(n - n_pos)]
    s = -np.arange(n, dtype=float)
    assert M.challenge_score(y, s, num_permutations=1) == pytest.approx(LB.budget(n) / n_pos)


def test_negatives_in_budget_reds():
    neg, orig = LB.negatives_in_budget(0.286, "REDS-II")
    assert neg == pytest.approx(686 - 0.286 * 280)
    assert orig == pytest.approx(neg / 48)


def test_elsa_hypergeom_p_is_half_at_the_random_expectation():
    exp_tp = 280 * 686 / 13739
    p = LB.elsa_hypergeom_p(round(exp_tp) / 280)
    assert 0.3 < p < 0.7
    assert LB.elsa_hypergeom_p(0.164) < 1e-6


def test_auroc_null_z_matches_mann_whitney_variance():
    z = LB.auroc_null_z(0.55, 280, 13459)
    se0 = math.sqrt((280 + 13459 + 1) / (12 * 280 * 13459))
    assert z == pytest.approx(0.05 / se0)


def _toy_board():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.uniform(0.05, 0.5, 30) for c in ("tpr_REDS-II", "tpr_SaMi-Trop 3", "tpr_ELSA-Brasil")})
    df["mean3"] = df[["tpr_REDS-II", "tpr_SaMi-Trop 3", "tpr_ELSA-Brasil"]].mean(axis=1)
    return df


def test_variance_shares_sum_to_one():
    s = LB.variance_shares(_toy_board())
    assert sum(s.values()) == pytest.approx(1.0)


def test_elsa_reliability_bounds():
    r = LB.elsa_reliability(_toy_board())
    assert r["reliability"] < 1
    assert r["sampling_var_mean"] > 0


def test_p1_c1_and_p2_logic():
    row = pd.Series({"tpr_REDS-II": 0.3, "tpr_SaMi-Trop 3": 0.3, "tpr_ELSA-Brasil": 0.1,
                     "auroc_REDS-II": 0.75, "auroc_SaMi-Trop 3": 0.76, "auroc_ELSA-Brasil": 0.55})
    assert LB.p1_holds(row) and LB.c1_holds(row)
    assert not LB.p1_holds(row.copy().replace({0.55: 0.61}))
    assert LB.p1_frozen_holds(row)
    # ELSA AUROC under 0.60 but not the lowest: the drafted P-1 holds, the frozen one does not
    low = row.copy()
    low["auroc_REDS-II"] = 0.50
    assert LB.p1_holds(low) and not LB.p1_frozen_holds(low)
    row["mean3"] = (0.3 + 0.3 + 0.1) / 3
    ref = row.copy()
    near = row.copy()
    near["tpr_REDS-II"] += 0.049
    near["mean3"] = (near["tpr_REDS-II"] + 0.3 + 0.1) / 3
    assert LB.p2_window(near, ref)
    far = row.copy()
    far["tpr_REDS-II"] += 0.06
    far["mean3"] = (far["tpr_REDS-II"] + 0.3 + 0.1) / 3
    assert not LB.p2_window(far, ref)


def test_age_only_continuous_matches_the_binormal_closed_form():
    r = LB.age_only_continuous()
    a = LB.ELSA_AGE
    assert r["auroc"] == pytest.approx(stats.norm.cdf(5.3 / math.hypot(a["pos_sd"], a["neg_sd"])))
    # the threshold fills exactly 5% of the cohort
    prev = 280 / 13739
    share = prev * stats.norm.sf(r["threshold_age"], 57.4, 9.1) + (1 - prev) * stats.norm.sf(r["threshold_age"], 52.1, 9.2)
    assert share == pytest.approx(0.05, abs=1e-6)


def test_age_only_integer_untruncated_close_to_continuous():
    c = LB.age_only_continuous()
    i = LB.age_only_integer(truncate=False)
    assert i["auroc"] == pytest.approx(c["auroc"], abs=0.005)
    assert i["tpr_at_5"] == pytest.approx(c["tpr_at_5"], abs=0.01)


def test_age_only_integer_ties_get_expected_credit():
    # identical class distributions -> chance: AUROC 0.5 and TPR@5% = 0.05
    a = dict(neg_mean=50, neg_sd=10, pos_mean=50, pos_sd=10, lo=35, hi=74)
    r = LB.age_only_integer(a, truncate=True)
    assert r["auroc"] == pytest.approx(0.5, abs=1e-9)
    assert r["tpr_at_5"] == pytest.approx(0.05, abs=1e-9)


# ---------------------------------------------------------------- corpus facts

def _toy_meta():
    rows = []
    pid = 0
    for outer in range(5):
        for inner in range(4):
            for j in range(10):
                rows.append(dict(record=f"r{outer}{inner}{j}", source="CODE-15%", patient_key=f"p{pid // 2}",
                                 outer_fold=outer, inner_fold=inner, duration_s=10.24 if j % 2 else 7.335,
                                 label_any_positive=float(j == 0), chagas_raw=int(j == 0 and inner % 2 == 0),
                                 normal_ecg=float(j % 3 == 0), age=50.0 + j, sex="Male" if j % 2 else "Female",
                                 RBBB=0.0))
                pid += 1
    return pd.DataFrame(rows)


def test_selection_overlap_is_three_quarters():
    m = _toy_meta()
    ov = FD.selection_overlap(m)
    for k, n in ov["selection_size"].items():
        assert n == 40                      # 4 other outer folds x 10 records of inner fold 3
    for d in ov["pairs"].values():
        assert d["selection_shared"] == 30  # 3 shared outer folds
    assert ov["union_selection"] == 50


def test_prepare_flags_inherited_labels():
    m = FD.prepare(_toy_meta())
    inh = m[m["inherited"]]
    assert (inh["label_any_positive"] == 1).all() and (inh["chagas_raw"] == 0).all()
    assert m["records_per_patient"].min() >= 1


# ---------------------------------------------------------------- duplicates

def test_hash_rows_identical_arrays():
    a = np.random.default_rng(0).normal(size=(3, 20, 12)).astype(np.float32)
    a[2] = a[0]
    h = DU.hash_rows(a)
    assert h[0] == h[2] and h[0] != h[1]


def test_duplicate_groups_and_characterise():
    meta = pd.DataFrame({
        "record": ["a", "b", "c", "d", "e"], "source": ["CODE-15%"] * 5,
        "patient_key": ["p1", "p1", "p2", "p3", "p4"], "outer_fold": [0, 0, 1, 2, 3],
        "label_any_positive": [0.0, 0.0, 1.0, 0.0, 0.0], "age": [50, 50, 60, 61, 40.0]})
    hashes = ["x", "x", "y", "y", "z"]
    groups = DU.duplicate_groups(meta, hashes)
    s = DU.summarise(groups)
    assert s["dup_groups"] == 2 and s["dup_rows"] == 4
    assert s["dup_groups_cross_patient"] == 1 and s["dup_groups_cross_fold"] == 1
    assert s["dup_groups_label_conflict"] == 1
    c = DU.characterise(meta, pd.Series(hashes))
    assert c["dup_excess_rows"] == 2
    assert c["leak_rows_all_folds"] == 2 and c["leak_rows_all_folds_positive"] == 1


# ---------------------------------------------------------------- near duplicates

def test_valid_region_follows_the_anchor_pad_rule():
    start, length = ND.valid_region([2934, 4096, 5000], [400, 400, 500])
    assert start.tolist() == [208, 0, 0]          # 1,833 resampled samples padded symmetrically to 2,250
    assert length.tolist() == [1833, 2250, 2250]


def test_signature_ignores_gain_offset_and_padding_position():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1833, 12)).cumsum(axis=0).astype(np.float32)
    short = np.zeros((2250, 12), np.float32)
    short[208:208 + 1833] = x
    long_ = np.zeros((2250, 12), np.float32)
    long_[:1833] = 3.0 * x + np.linspace(-1, 1, 12)          # other gain, per-lead offset, head position
    for win in ND.WINDOWS.values():
        a = ND.signature(short, 208, 1833, win)
        b = ND.signature(long_, 0, 2250, win)
        assert float(a @ b) == pytest.approx(1.0, abs=1e-5)
        assert float(a @ a) == pytest.approx(1.0, abs=1e-5)
        other = ND.signature(rng.normal(size=(2250, 12)).cumsum(axis=0).astype(np.float32), 0, 2250, win)
        assert abs(float(a @ other)) < 0.2
    assert ND.signature(short, 208, 1833, (250, 1600)) is None   # too short for the window


def test_signature_ignores_samples_outside_the_window():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(2250, 12)).astype(np.float32)
    y = x.copy()
    y[:249] = 0.0                                               # before the window (offset 250, one sample of lag)
    y[1500:] = 5.0                                              # after the 1-6 s window
    w = ND.WINDOWS["1-6s"]
    assert float(ND.signature(x, 0, 2250, w) @ ND.signature(y, 0, 2250, w)) == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------- selection evidence

def test_expected_tpr_perfect_and_reversed_rankings():
    n_pos, n_neg = 20, 2000
    is_pos = np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]
    good = np.r_[np.linspace(10, 11, n_pos), np.linspace(0, 1, n_neg)]
    assert SE.expected_tpr(good, is_pos, np.ones(n_pos + n_neg))[0] == pytest.approx(1.0)
    bad = -good
    assert SE.expected_tpr(bad, is_pos, np.ones(n_pos + n_neg))[0] == pytest.approx(0.0, abs=1e-12)


def test_expected_tpr_matches_simulated_frames_with_the_official_scorer():
    rng = np.random.default_rng(1)
    n_pos, n_neg = 60, 6000
    s = np.r_[rng.normal(1.2, 1, n_pos), rng.normal(0, 1, n_neg)]
    is_pos = np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]
    expected = SE.expected_tpr(s, is_pos, np.ones(len(s)))[0]
    sims = []
    for _ in range(300):
        neg = rng.choice(np.arange(n_pos, n_pos + n_neg), 49 * n_pos, replace=False)
        idx = np.r_[np.arange(n_pos), neg]
        sims.append(M.challenge_score(is_pos[idx].astype(float), s[idx], num_permutations=1))
    assert expected == pytest.approx(np.mean(sims), abs=0.01)


def test_expected_tpr_weights_equal_duplication():
    rng = np.random.default_rng(2)
    s = rng.normal(size=500)
    is_pos = np.zeros(500, bool)
    is_pos[:30] = True
    w = np.ones(500)
    w[:10] = 2.0
    dup = np.r_[np.arange(500), np.arange(10)]
    a = SE.expected_tpr(s, is_pos, w)[0]
    b = SE.expected_tpr(s[dup], is_pos[dup], np.ones(len(dup)))[0]
    assert a == pytest.approx(b)


def test_expected_tpr_batch_rows_are_independent():
    rng = np.random.default_rng(3)
    s = rng.normal(size=400)
    is_pos = rng.random(400) < 0.1
    W = rng.poisson(1.0, size=(4, 400)).astype(float)
    batch = SE.expected_tpr(s, is_pos, W)
    single = [SE.expected_tpr(s, is_pos, W[i])[0] for i in range(4)]
    assert batch == pytest.approx(single)


def test_patient_weights_count_each_patient_once():
    df = pd.DataFrame({"record": list("abcd"), "patient_key": ["p", "p", "q", "r"]})
    w = SE.patient_weights(df)
    assert w.tolist() == [0.5, 0.5, 1.0, 1.0]


def _frame_toy(extra_short_records: int):
    """>= 8 s CODE-15% positives and negatives; patient 'p' also has records outside every frame."""
    rng = np.random.default_rng(4)
    rows = []
    for i in range(40):                                        # 40 single-record negatives
        rows.append(dict(record=f"n{i}", patient_key=f"n{i}", source="CODE-15%", label=0,
                         score=float(rng.normal()), normal_ecg=1, duration_s=10.24))
    for j in range(3):                                         # patient p: 3 identical long positive records
        rows.append(dict(record=f"p{j}", patient_key="p", source="CODE-15%", label=1, score=2.0,
                         normal_ecg=1, duration_s=10.24))
    for j in range(extra_short_records):                       # ... and short records (outside every frame)
        rows.append(dict(record=f"ps{j}", patient_key="p", source="CODE-15%", label=1, score=2.0,
                         normal_ecg=1, duration_s=7.335))
    rows.append(dict(record="q0", patient_key="q", source="CODE-15%", label=1, score=-1.0, normal_ecg=1,
                     duration_s=10.24))
    rows.append(dict(record="s0", patient_key="s", source="SaMi-Trop", label=1, score=0.5, normal_ecg=0,
                     duration_s=10.24))
    return pd.DataFrame(rows)


def test_patient_weights_are_computed_within_each_frame():
    # records of patient p outside the frames (short format) must not change its weight inside them
    a = SE.run_analogues_patient_weighted(_frame_toy(0))
    b = SE.run_analogues_patient_weighted(_frame_toy(5))
    for key in ("reds", "sami", "elsa", "T3"):
        assert a[key][0] == pytest.approx(b[key][0])
    # weighting p once equals keeping one of its (identical) records, record-weighted
    one = _frame_toy(0).drop(index=[41, 42]).reset_index(drop=True)
    ref = SE.run_analogues(one, np.ones(len(one)))
    for key in ("reds", "sami", "elsa", "T3"):
        assert a[key][0] == pytest.approx(ref[key][0])
    # the whole-set weighting (the old bug) would have given p weight 1/8 instead of 1/3
    w_all = SE.patient_weights(_frame_toy(5))
    assert w_all[40] == pytest.approx(1 / 8)


def test_patient_weighting_one_class_at_a_time():
    df = _frame_toy(5)
    both = SE.run_analogues_patient_weighted(df, "both")
    neg = SE.run_analogues_patient_weighted(df, "neg")
    pos = SE.run_analogues_patient_weighted(df, "pos")
    rec = SE.run_analogues(df, np.ones(len(df)))
    # negatives are single-record patients here: re-weighting them changes nothing
    assert neg["reds"][0] == pytest.approx(rec["reds"][0])
    assert pos["reds"][0] == pytest.approx(both["reds"][0])
    with pytest.raises(ValueError):
        SE.run_analogues_patient_weighted(df, "all")


def test_fold_t_minimum_signflip_p():
    ft = SE.fold_t({1: 0.01, 2: 0.02, 3: 0.03, 4: 0.015})
    assert ft["exact_signflip_min_p_one_sided"] == pytest.approx(1 / 16)
    assert ft["n_positive"] == 4
