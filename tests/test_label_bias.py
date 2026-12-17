"""src/compass/label_bias.py: label provenance, policies, percentiles, cluster bootstrap (synthetic data only)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.compass import label_bias as LB  # noqa: E402
from src.data.labels import apply_all_policies  # noqa: E402
from src.eval import metrics as M  # noqa: E402


def toy_meta() -> pd.DataFrame:
    """Five CODE patients, one SaMi-Trop, one PTB-XL record.

    p1: + + (consistent positive)        p2: - - - (consistent negative)
    p3: - + at ages 50, 52 (neg_to_pos)  p4: + - + at ages 40, 41, 42 (both directions; majority positive)
    p5: + - at the same age (same_age; tie)
    """
    rows = [
        ("c/1", "code15:1", 1, 60), ("c/2", "code15:1", 1, 61),
        ("c/3", "code15:2", 0, 30), ("c/4", "code15:2", 0, 31), ("c/5", "code15:2", 0, 32),
        ("c/6", "code15:3", 0, 50), ("c/7", "code15:3", 1, 52),
        ("c/8", "code15:4", 1, 40), ("c/9", "code15:4", 0, 41), ("c/10", "code15:4", 1, 42),
        ("c/11", "code15:5", 1, 70), ("c/12", "code15:5", 0, 70),
    ]
    df = pd.DataFrame(rows, columns=["record", "patient_key", "chagas_raw", "age"])
    df["source"] = LB.CODE_SOURCE
    extra = pd.DataFrame([
        ("s/1", "samitrop:1", 1, 55, LB.SAMI_SOURCE),
        ("p/1", "ptbxl:1", 0, 300, LB.PTBXL_SOURCE),
    ], columns=["record", "patient_key", "chagas_raw", "age", "source"])
    df = pd.concat([df, extra], ignore_index=True)
    df["age"] = df["age"].astype(float)
    df["RBBB"] = [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, np.nan, 0]
    df = apply_all_policies(df)
    return df


def test_patient_table_and_categories():
    m = toy_meta()
    pt = LB.patient_table(m)
    assert set(pt.index) == {f"code15:{i}" for i in range(1, 6)}
    assert pt["conflicting"].sum() == 3
    assert pt.loc["code15:5", "tie"] and not pt.loc["code15:4", "tie"]
    assert pt.loc["code15:4", "majority"] == "majority_pos"
    assert pt.loc["code15:3", "majority"] == "tie"
    cat = LB.exam_category(m)
    assert list(cat[:2]) == ["consistent_pos"] * 2
    assert list(cat[2:5]) == ["consistent_neg"] * 3
    assert list(cat[5:7]) == ["conflict_neg", "conflict_pos"]
    assert cat.iloc[-2] == "samitrop_pos" and cat.iloc[-1] == "ptbxl_neg"


def test_conflict_order_patterns():
    order = LB.conflict_order(toy_meta())
    assert order.loc["code15:3", "pattern"] == "neg_to_pos"
    assert order.loc["code15:4", "pattern"] == "both_directions"
    assert order.loc["code15:5", "pattern"] == "same_age"
    assert order.loc["code15:4", "n_neg_then_pos"] == 1 and order.loc["code15:4", "n_pos_then_neg"] == 1


def test_within_patient_contrast():
    d = LB.within_patient_contrast(toy_meta(), "RBBB")
    # p3: pos exams RBBB 0, neg 1 -> -1; p4: pos (1, 0) mean 0.5, neg 1 -> -0.5; p5: 0 - 0 = 0
    assert d.loc["code15:3"] == -1.0 and d.loc["code15:4"] == -0.5 and d.loc["code15:5"] == 0.0


def test_within_patient_contrast_informative_drops_constant_patients():
    m = toy_meta()
    varies = LB.within_patient_varies(m, "RBBB")
    # p3 (1, 0) and p4 (1, 1, 0) vary; p5 (0, 0) does not and contributes exactly 0 to the full contrast
    assert bool(varies.loc["code15:3"]) and bool(varies.loc["code15:4"]) and not bool(varies.loc["code15:5"])
    di = LB.within_patient_contrast_informative(m, "RBBB")
    assert set(di.index) == {"code15:3", "code15:4"}
    assert di.mean() == pytest.approx(-0.75)
    full = LB.within_patient_contrast(m, "RBBB")
    # the full mean is the informative mean diluted by the share of informative patients
    assert full.mean() == pytest.approx(di.mean() * len(di) / len(full))


def test_policy_counts_match_policy_columns():
    m = toy_meta()
    c = LB.policy_counts(m).set_index(["source", "policy"])
    r = c.loc[("code15", "any_positive")]
    assert r["records_pos"] == 9 and r["records_neg"] == 3 and r["records_dropped"] == 0
    assert r["patients_pos"] == 4 and r["patients_neg"] == 1
    r = c.loc[("code15", "drop_conflicting")]
    assert r["records_pos"] == 2 and r["records_dropped"] == 7 and r["patients_dropped"] == 3
    r = c.loc[("code15", "exam_level")]
    assert r["records_pos"] == 6 and r["patients_pos"] == 4
    for p in LB.POLICY_ORDER:
        assert c.loc[("samitrop", p), "records_pos"] == 1 and c.loc[("ptbxl", p), "records_neg"] == 1
        assert c.loc[("all", p), "records_kept"] == c.loc[("code15", p), "records_kept"] + 2


def test_transition_table_is_deterministic_per_cell():
    t = LB.transition_table(toy_meta())
    assert t["n_records"].sum() == 12
    row = t[(t["category"] == "conflict_neg") & (t["majority"] == "tie")].iloc[0]
    assert row["any_positive"] == "1" and row["majority_tie_positive"] == "1"
    assert row["majority_tie_negative"] == "0" and row["exam_level"] == "0" and row["drop_conflicting"] == "dropped"
    d = LB.policy_disagreement(toy_meta())
    assert (np.diag(d.to_numpy()) == 0).all() and (d.to_numpy() == d.to_numpy().T).all()
    assert d.loc["any_positive", "drop_conflicting"] == 7


def test_reference_percentile_mean_equals_auroc():
    rng = np.random.default_rng(0)
    neg = rng.normal(0, 1, 500).round(1)  # ties on purpose
    pos = rng.normal(1, 1, 60).round(1)
    s = np.concatenate([pos, neg])
    ref = np.r_[np.zeros(60, bool), np.ones(500, bool)]
    u = LB.reference_percentile(s, ref)
    y = np.r_[np.ones(60), np.zeros(500)]
    assert np.isclose(M.mean(u[:60]), M.auroc(y, s))
    assert np.isclose(M.mean(u[60:]), 0.5)


def test_reference_percentile_is_per_stratum():
    s = np.array([0.0, 1.0, 10.0, 11.0, 0.5, 10.5])
    ref = np.array([1, 1, 1, 1, 0, 0], bool)
    strata = [np.array(["a", "a", "b", "b", "a", "b"])]
    u = LB.reference_percentile(s, ref, strata)
    assert np.allclose(u[4:], [0.5, 0.5])  # each positive sits between its own stratum's two negatives
    u2 = LB.reference_percentile(s, ref, [np.array(["a", "a", "a", "a", "c", "a"])])
    assert np.isnan(u2[4])  # stratum without reference records


def test_above_keeps_missing():
    out = LB.above(np.array([0.99, 0.5, np.nan]), 0.95)
    assert out[0] == 1 and out[1] == 0 and np.isnan(out[2])
    assert M.share(out) == 0.5


def test_age_model_recovers_coefficients():
    rng = np.random.default_rng(1)
    age = rng.uniform(20, 90, 4000)
    male = rng.integers(0, 2, 4000)
    a = (age - 50) / 10
    score = 0.3 + 0.25 * a - 0.02 * a * a + 0.1 * male + rng.normal(0, 0.01, 4000)
    coef = LB.fit_age_model(score, age, male)
    assert np.allclose(coef, [0.3, 0.25, -0.02, 0.1], atol=0.01)
    r = LB.age_residual(score, age, male, coef)
    assert abs(r.mean()) < 0.01 and LB.age_r2(score, age, male, coef) > 0.99


def test_cluster_bootstrap_is_paired_and_deterministic():
    rng = np.random.default_rng(2)
    n_pat = 300
    pat = np.repeat(np.arange(n_pat), 2)
    y = np.repeat((rng.random(n_pat) < 0.2).astype(float), 2)
    a = y + rng.normal(0, 1, y.size)
    fns = {"auroc": M.auroc, "tpr_at_5": M.challenge_score_fast}
    p1, r1 = LB.cluster_bootstrap(fns, y, {"a": a, "b": a.copy()}, pat, n_bootstrap=40, seed=3)
    p2, r2 = LB.cluster_bootstrap(fns, y, {"a": a, "b": a.copy()}, pat, n_bootstrap=40, seed=3)
    assert p1 == p2 and all(np.array_equal(r1[k], r2[k], equal_nan=True) for k in r1)
    # identical models on the same resamples: paired differences are exactly zero
    assert np.allclose(r1[("a", "auroc")] - r1[("b", "auroc")], 0)
    assert np.isclose(p1[("a", "auroc")], M.auroc(y, a))
    lo, hi, _ = LB.percentile_interval(r1[("a", "auroc")], p1[("a", "auroc")])
    assert lo <= p1[("a", "auroc")] <= hi


def test_cluster_index_rejects_mixed_clusters():
    with pytest.raises(ValueError):
        LB.cluster_index(np.array([1, 0, 0]), np.array(["x", "x", "y"]))
    idx = LB.cluster_index(np.array([1, 1, 0, 0, 0]), np.array(["x", "x", "y", "z", "z"]))
    draw = idx.draw(np.random.default_rng(0))
    # a resample keeps whole clusters: the positive cluster contributes its two records together
    assert (np.isin(draw, [0, 1]).sum()) % 2 == 0


def test_formats_and_bands():
    m = pd.DataFrame({"fs": [400, 400, 500, 400], "n_samples": [2934, 4096, 5000, 3000]})
    assert list(LB.record_format(m)) == ["7.3s", "10.2s", "10s", "other"]
    assert list(LB.duration_class([7.335, 10.24, 8.0, 7.99])) == ["short", "long", "long", "short"]
    assert list(LB.age_decade([25, 30, 79, 85, 300, np.nan])) == ["<30", "30-39", "70-79", ">=80", "", ""]
    assert list(LB.exams_per_patient_class([1, 2, 3, 4, 6, 7, 30])) == ["1", "2-3", "2-3", "4-6", "4-6", ">=7", ">=7"]


def test_duplicate_groups():
    rows = np.array([[0.0, 1.0], [0.0, 1.0], [2.0, 3.0], [0.0, 1.0], [5.0, 5.0]], dtype=np.float32)
    g = LB.duplicate_groups(LB.row_digests(rows), keys=["a", "a", "b", "c", "d"])
    assert sorted(g["row"]) == [0, 1, 3] and g["group"].nunique() == 1
    assert sorted(g["key"]) == ["a", "a", "c"]
