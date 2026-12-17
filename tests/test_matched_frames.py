"""R8 demographically matched test-cohort analogues and ``T3m`` (``src/compass/matched_frames.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.compass import cohort_frames as CF
from src.compass import duration as D
from src.compass import matched_frames as MF
from src.compass import provenance_frames as PF

KW = dict(n_bootstrap=12, ci_permutations=4, point_permutations=20)


def synthetic_fold(n=60000, seed=0, score_fn=None):
    """One scored fold with CODE-15% (mixed labels, two formats), SaMi-Trop (all positive), PTB-XL (all negative),
    where positives are older than negatives, as in CODE-15%."""
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.9, 0.01, 0.09])
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0, rng.random(n) < 0.02)).astype(int)
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.34, 10.24], size=n, p=[0.6, 0.4]))
    normal_ecg = np.where(rng.random(n) < 0.35, 1.0, 0.0)
    age = np.clip(np.where(label == 1, rng.normal(61, 14, n), rng.normal(52, 18, n)), 18, 95).round()
    male = rng.random(n) < np.where(label == 1, 0.37, 0.41)
    score = rng.standard_normal(n) + 2.0 * label - 1.2 * label * normal_ecg + 0.03 * (age - 50)
    if score_fn is not None:
        score = score_fn(rng, label, age, male, n)
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)], "source": source,
        "label": label, "score": score, "near_normal_six": np.where(source == "SaMi-Trop", np.nan, normal_ecg),
        "normal_ecg": normal_ecg, "age": age, "sex": np.where(male, "Male", "Female"),
        "age_band": np.where(age < 40, "<40", np.where(age <= 60, "40-60", ">60")),
        "fs": np.where(source == "PTB-XL", 500, 400), "duration_s": duration, "outer_fold": 0, "inner_fold": -1,
    })


@pytest.fixture(scope="module")
def fold():
    return synthetic_fold()


@pytest.fixture(scope="module")
def long(fold):
    return PF._long(fold, D.LONG_SECONDS)


@pytest.fixture(scope="module")
def built(long):
    return MF.constructions(long)


# --- the sampling primitives ---------------------------------------------------------------------------------


def test_draw_weighted_multiplicities_and_expectation():
    rng = np.random.default_rng(1)
    pool = np.arange(50) * 3
    w = rng.random(50) ** 3
    w /= w.sum()
    n = 120
    counts = np.zeros(50)
    for _ in range(4000):
        got = MF.draw_weighted(pool, w, n, rng)
        assert len(got) == n and np.all(np.diff(got) >= 0)
        c = np.bincount(got // 3, minlength=50)
        e = n * w
        assert np.all((c == np.floor(e)) | (c == np.ceil(e)))      # floor or ceil, never further
        counts += c
    assert np.allclose(counts / 4000, n * w, atol=0.05)            # expectation is exactly n w


def test_uniform_full_pool_is_the_pool():
    pool = np.array([7, 3, 11, 5])
    got = MF.draw_weighted(pool, np.full(4, 0.25), 4, np.random.default_rng(0))
    assert got.tolist() == [3, 5, 7, 11]


def test_balance_weights_hits_the_targets():
    rng = np.random.default_rng(2)
    age = rng.uniform(20, 90, 5000).round()
    male = (rng.random(5000) < 0.4).astype(int)
    w = MF.balance_weights(age, male, age_mean=57.4, age_sd=9.1, male_share=0.596)
    p = MF.weighted_profile(age, male, w)
    assert p["age_mean"] == pytest.approx(57.4, abs=1e-6)
    assert p["age_sd"] == pytest.approx(9.1, abs=1e-6)
    assert p["male"] == pytest.approx(0.596, abs=1e-6)
    assert np.all(w > 0) and w.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        MF.balance_weights(age, male, age_mean=150.0, age_sd=1.0, male_share=0.5)   # outside the pool's reach
    with pytest.raises(ValueError):
        MF.balance_weights(age, np.zeros(5000, dtype=int), age_mean=50.0, age_sd=10.0, male_share=0.5)


def test_match_weights_reproduce_the_positive_cells_and_borrow_empty_ones():
    pos_age = np.array([30, 31, 62, 63, 88, 90.0])
    pos_male = np.array([0, 0, 1, 1, 0, 0])
    neg_age = np.array([30, 33, 34, 60, 61, 64, 64, 70, 80, 81.0])
    neg_male = np.array([0, 0, 0, 1, 1, 1, 1, 0, 0, 0])
    w, borrowed = MF.match_weights(MF.age_cells(pos_age, pos_male), np.full(6, 1 / 6), MF.age_cells(neg_age, neg_male))
    cells = MF.age_cells(neg_age, neg_male)
    share = pd.Series(w).groupby(cells).sum()
    assert share[MF.age_cells([30.0], [0])[0]] == pytest.approx(2 / 6)           # [30, 35), female
    assert share[MF.age_cells([62.0], [1])[0]] == pytest.approx(2 / 6)           # [60, 65), male
    # women >= 85 have no negative: they borrow the nearest female band with negatives ([80, 85))
    assert borrowed == 1 and share[MF.age_cells([80.0], [0])[0]] == pytest.approx(2 / 6)
    assert w[7] == 0.0                                                            # [70, 75) women: no positive


# --- frames ----------------------------------------------------------------------------------------------------


def test_components_hold_the_right_records(long, built):
    assert set(MF.COMPONENTS) <= set(built)
    lab, src = long["label"].to_numpy(), long["source"].to_numpy()
    age, nor = long["age"].to_numpy(), long["normal_ecg"].to_numpy()
    code_neg = (lab == 0) & (src == "CODE-15%")
    want = {"L2m_reds": (lab == 1) & (src == "CODE-15%"), "L2m_sami": (lab == 1) & (src == "SaMi-Trop"),
            "L2m_elsa": (lab == 1) & (src == "CODE-15%") & (nor == 1) & (age >= 35) & (age < 75)}
    for name, pos in want.items():
        cons = built[name][0]
        assert np.array_equal(cons.pos_pool, np.flatnonzero(pos)), name
        frame = cons.draw(np.random.default_rng(3))
        p, n = frame[: cons.n_pos], frame[cons.n_pos:]
        assert np.array_equal(np.sort(p), cons.pos_pool), name            # unweighted positives: each exactly once
        assert len(n) == 49 * cons.n_pos, name                              # exactly 2%
        assert code_neg[n].all(), name                                      # CODE-15% negatives only, never PTB-XL
        assert (long["duration_s"].to_numpy()[frame] >= 8).all(), name
    elsa = built["L2m_elsa"][0]
    assert ((age[elsa.neg_pool] >= 35) & (age[elsa.neg_pool] < 75)).all()
    assert (nor[built["L2m_sami_pheno"][0].neg_pool] == 0).all()


def test_frames_never_read_scores(fold):
    a = MF.constructions(PF._long(fold, 8.0))
    other = fold.assign(score=np.random.default_rng(9).standard_normal(len(fold)))
    b = MF.constructions(PF._long(other, 8.0))
    for name in MF.SPECS:
        fa, fb = a[name][0].point_frames(11), b[name][0].point_frames(11)
        assert all(np.array_equal(x, y) for x, y in zip(fa, fb)), name


def test_matching_removes_an_age_only_score():
    """A score that is age alone wins the unmatched REDS-II analogue and sits at chance on the matched one."""
    f = synthetic_fold(n=150000, seed=4, score_fn=lambda rng, lab, age, male, n: age + 1e-3 * rng.standard_normal(n))
    long = PF._long(f, 8.0)
    unmatched = CF.constructions(long)["L2_code_hard"][0]
    labels, scores = long["label"].to_numpy(float), long["score"].to_numpy(float)
    raw = np.mean([MF.M.auroc(labels[i], scores[i]) for i in unmatched.point_frames(0)])
    cons = MF.constructions(long, names=["L2m_reds"], n_frames=10)["L2m_reds"][0]
    auc = MF.point_value(long, cons, 0, MF.M.auroc)
    tpr = MF.point_value(long, cons, 0, lambda y, s: MF.M.challenge_score_fast(y, s, num_permutations=20))
    assert raw > 0.6
    assert abs(auc - 0.5) < 0.03          # age carries nothing once negatives are matched (5-year cells)
    assert tpr < 0.12


def test_elsa_contrast_reproduces_the_target(built, long):
    cons = built["L2m_elsa"][0]
    a = cons.attrs
    t = MF.ELSA_CONTRAST
    assert a["pos_age_mean"] - a["neg_age_mean"] == pytest.approx(t.d_age, abs=1e-6)
    assert a["neg_age_sd"] == pytest.approx(t.age_sd, abs=1e-6)
    assert MF.odds(a["pos_male"]) / MF.odds(a["neg_male"]) == pytest.approx(t.male_or, rel=1e-6)
    # the frames carry it: over many frames the negatives' age gap and sex odds ratio converge to the target
    age, male = long["age"].to_numpy(), (long["sex"].to_numpy() == "Male").astype(float)
    negs = np.concatenate([fr[cons.n_pos:] for fr in cons.point_frames(5)] +
                          [cons.draw(np.random.default_rng(s))[cons.n_pos:] for s in range(40)])
    assert age[cons.pos_pool].mean() - age[negs].mean() == pytest.approx(t.d_age, abs=0.3)
    assert MF.odds(male[cons.pos_pool].mean()) / MF.odds(male[negs].mean()) == pytest.approx(t.male_or, rel=0.05)


def test_absolute_profiles_are_met(built):
    for name, pos_key, neg_key in (("L2m_elsa_absolute", "elsa_pos", "elsa_neg"),
                                   ("L2m_reds_absolute", "reds_pos", "reds_neg")):
        a = built[name][0].attrs
        for side, key in (("pos", pos_key), ("neg", neg_key)):
            p = MF.PROFILES[key]
            assert a[f"{side}_age_mean"] == pytest.approx(p.age_mean, abs=1e-6), name
            assert a[f"{side}_age_sd"] == pytest.approx(p.age_sd, abs=1e-6), name
            assert a[f"{side}_male"] == pytest.approx(p.male, abs=1e-6), name


def test_copies_repeat_each_distinct_negative(built):
    for name, k in (("L2m_reds_copies", 48), ("L2m_sami_copies", 19)):
        cons = built[name][0]
        frame = cons.draw(np.random.default_rng(6))
        neg = frame[cons.n_pos:]
        _, counts = np.unique(neg, return_counts=True)
        assert np.all(counts % k == 0), name
        n_neg, distinct, kk = cons.sizes(cons.n_pos)
        assert kk == k and len(neg) == n_neg == distinct * k and abs(cons.n_pos / (cons.n_pos + n_neg) - 0.02) < 0.002
        assert n_neg >= 49 * cons.n_pos                                     # never above 2% prevalence


def test_individual_matching_is_same_sex_and_close_in_age(long, built):
    cons = built["L2m_reds_individual"][0]
    age, male = cons.age, cons.male
    rng = np.random.default_rng(7)
    p = cons.pos_pool[:150]     # real >= 8 s folds hold ~0.7% positives; the synthetic long stratum holds 2%
    negs, gap = MF.individual_match(age[p], male[p], cons.neg_pool, age[cons.neg_pool], male[cons.neg_pool], 49, rng)
    assert len(negs) == 49 * len(p) and len(np.unique(negs)) == len(negs)     # without replacement
    assert gap < 2.0
    assert male[negs].mean() == pytest.approx(male[p].mean(), abs=1e-9)        # exactly the positives' sex mix


def test_rows_composite_and_intervals(fold):
    res = MF.matched_sets(fold, seed=5, **KW)
    assert set(MF.EVAL_SETS) <= set(res)
    comp = res[MF.COMPOSITE][0]
    assert comp.value == pytest.approx(np.mean([res[n][0].value for n in MF.COMPONENTS]), abs=1e-12)
    assert comp.extra == {n: res[n][0].value for n in MF.COMPONENTS}
    for rows in res.values():
        for r in rows:
            assert r.ci_low <= r.value <= r.ci_high
    assert "REDS-II~L2m_reds" in comp.notes
    pe = MF.point_estimates(fold, seed=5, point_permutations=KW["point_permutations"])
    for name in MF.EVAL_SETS:
        assert pe[name] == pytest.approx(res[name][0].value, abs=1e-12), name


def test_perfect_scores_give_one(fold):
    f = fold.assign(score=fold["label"].astype(float) + 1e-6 * np.arange(len(fold)))
    pe = MF.point_estimates(f, seed=0, point_permutations=10)
    assert all(v == 1.0 for v in pe.values())


def test_with_age_joins_and_requires_columns(fold):
    meta = fold[["record", "age", "sex"]].copy()
    bare = fold.drop(columns=["age"])
    joined = MF.with_age(bare, meta)
    assert np.array_equal(joined["age"].to_numpy(), fold["age"].to_numpy())
    with pytest.raises(ValueError):
        MF.constructions(PF._long(bare, 8.0))


def test_determinism(built):
    for name in MF.COMPONENTS:
        cons = built[name][0]
        a, b = cons.point_frames(123), cons.point_frames(123)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_specs_are_validated():
    with pytest.raises(ValueError):
        MF.FrameSpec("code", "code", MF.MATCH, MF.MATCH)              # positives cannot be frequency-matched
    with pytest.raises(ValueError):
        MF.FrameSpec("code", "code", MF.OWN, MF.INDIVIDUAL, copies=3)
    with pytest.raises(ValueError):
        MF.FrameSpec("code", "code", MF.OWN, MF.Target("bogus"))


def test_sami3_contrast_and_screen_enrichment(built, long):
    """``L2m_sami`` carries the derived SaMi-Trop 3 contrast; ``L2m_sami_screen`` adds the screen's enrichment."""
    t = MF.SAMI3_CONTRAST
    for name in ("L2m_sami", "L2m_sami_screen", "L2m_sami_pheno"):
        a = built[name][0].attrs
        assert a["pos_age_mean"] - a["neg_age_mean"] == pytest.approx(t.d_age, abs=1e-6), name
        assert a["neg_age_sd"] == pytest.approx(t.age_sd, abs=1e-6), name
        assert MF.odds(a["pos_male"]) / MF.odds(a["neg_male"]) == pytest.approx(t.male_or, rel=1e-6), name
    plain = built["L2m_sami"][0].attrs["neg_abnormal_share"]
    screen = built["L2m_sami_screen"][0].attrs["neg_abnormal_share"]
    assert built["L2m_sami_pheno"][0].attrs["neg_abnormal_share"] == pytest.approx(1.0)
    assert plain < screen < 1.0                                           # enrichment between none and all
    with pytest.raises(ValueError):
        MF.FrameSpec("sami", "code", MF.OWN, MF.MATCH, neg_abnormal_share=0.5)   # a base needs balancing
    with pytest.raises(ValueError):
        MF.FrameSpec("sami", "code", MF.OWN, MF.SAMI3_CONTRAST, neg_abnormal_share=1.5)


def test_profiles_carry_the_checked_values():
    """R8 §1.1: Jidling 2023 Table 2 (ELSA sex row re-aligned) and the organisers' Tables 1-2 (derived)."""
    P = MF.PROFILES
    assert (P["elsa_pos"].age_mean, P["elsa_pos"].age_sd, P["elsa_pos"].male) == (57.4, 9.1, 0.596)
    assert (P["elsa_neg"].age_mean, P["elsa_neg"].age_sd, P["elsa_neg"].male) == (52.1, 9.2, 0.452)
    assert (P["reds_pos"].age_sd, P["reds_neg"].age_sd) == (9.8, 9.6)
    # the derived SaMi-Trop 3 profiles reproduce the published pooled means and female shares
    pre, post = 0.2850, 0.0206
    mp, mn = P["sami3_pos"].age_mean, P["sami3_neg"].age_mean
    assert pre * mp + (1 - pre) * mn == pytest.approx(58.4, abs=0.06)
    assert post * mp + (1 - post) * mn == pytest.approx(56.4, abs=0.06)
    fp, fn = 1 - P["sami3_pos"].male, 1 - P["sami3_neg"].male
    assert pre * fp + (1 - pre) * fn == pytest.approx(0.629, abs=0.001)
    assert post * fp + (1 - post) * fn == pytest.approx(0.626, abs=0.001)


def test_alternative_composite_is_the_mean_of_its_parts(fold):
    pe = MF.point_estimates(fold, seed=3, point_permutations=10)
    for alt, parts in MF.ALT_COMPOSITES.items():
        assert pe[alt] == pytest.approx(np.mean([pe[n] for n in parts]), abs=1e-12)
