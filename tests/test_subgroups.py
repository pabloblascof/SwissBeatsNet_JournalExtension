"""S6.4 subgroups (``src/compass/subgroups.py``) on synthetic data.

Checks the P5 coding, the strata (names, which positives and negatives each
set holds), the duration-aware 2% construction, the skip rule and the
equality of the scoring with :func:`duration.summarise`. Bootstrap and
permutation counts are small.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.compass import duration as D
from src.compass import p5_worst_group
from src.compass import subgroups as SG
from src.compass import utility as U

KW = dict(n_bootstrap=10, ci_permutations=4, point_permutations=16)


def synthetic_fold(n=15000, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.85, 0.03, 0.12])
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.34, 10.24], size=n, p=[0.5, 0.5]))
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0, (rng.random(n) < 0.03))).astype(float)
    age = rng.choice(["<40", "40-60", ">60"], size=n, p=[0.3, 0.35, 0.35]).astype(object)
    age[:40] = None  # a few missing ages, coded 'unknown' as P5 codes them
    sex = rng.choice(["Male", "Female"], size=n)
    score = rng.standard_normal(n) + 2.0 * label + 0.8 * label * (sex == "Male")
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(n)], "patient_key": [f"p{i}" for i in range(n)], "source": source,
        "label": label, "score": score, "age_band": age, "sex": sex, "near_normal_six": 1.0, "normal_ecg": 1.0,
        "duration_s": duration, "outer_fold": 0,
    })


@pytest.fixture(scope="module")
def fold():
    return synthetic_fold()


def _long(df):
    return U.with_source_code(df[D.long_mask(df)].reset_index(drop=True))


def test_codes_are_p5_codes(fold):
    age, sex = SG.p5_codes(fold)
    grp = p5_worst_group.groups(fold)
    assert all(g.split("|")[1:] == [a, s] for g, a, s in zip(grp, age, sex))
    assert (age[:40] == "unknown").all()


def test_tokens():
    assert [SG.token(v, SG.AGE_TOKENS) for v in ("<40", "40-60", ">60", "unknown")] == \
        ["lt40", "40to60", "gt60", "unknown"]
    assert [SG.token(v, SG.SEX_TOKENS) for v in ("Female", "Male")] == ["F", "M"]
    assert SG.token("SaMi-Trop", SG.SOURCE_TOKENS) == "samitrop" and SG.token("a b/c", {}) == "abc"


def test_strata_names_and_masks(fold):
    long = _long(fold)
    st = {s.eval_set: s for s in SG.strata(long)}
    assert list(st) == [
        "S64_pos_age_lt40", "S64_pos_age_40to60", "S64_pos_age_gt60", "S64_pos_age_unknown",
        "S64_pos_sex_F", "S64_pos_sex_M", "S64_pos_source_code15", "S64_pos_source_samitrop",
        "S64_within_age_lt40", "S64_within_age_40to60", "S64_within_age_gt60", "S64_within_age_unknown",
        "S64_within_sex_F", "S64_within_sex_M"]
    lab, src = long["label"].to_numpy(), long["source"].to_numpy()
    all_neg = (lab == 0) & np.isin(src, ["CODE-15%", "PTB-XL"])
    for name, s in st.items():
        assert (lab[s.pos_mask] == 1).all() and (lab[s.neg_mask] == 0).all()
        if s.question == "pos":
            assert (s.neg_mask == all_neg).all()  # every stratum against every negative
        else:
            codes = long["sex"] if s.axis == "sex" else long["age_band"].fillna("unknown")
            assert (codes[s.neg_mask] == s.value).all() and (codes[s.pos_mask] == s.value).all()
    assert (src[st["S64_pos_source_samitrop"].pos_mask] == "SaMi-Trop").all()
    assert not any(n.startswith("S64_within_source") for n in st)  # SaMi-Trop has no negatives


def test_subgroup_sets_rows(fold):
    out, skipped = SG.subgroup_sets(fold, seed=3, **KW)
    assert "S64_pos_sex_F" in out and "S64_within_age_gt60" in out
    for name, rows in out.items():
        assert [r.metric for r in rows] == ["tpr_at_5", "auroc"]
        for r in rows:
            assert r.ci_low <= r.value <= r.ci_high
            assert r.n_total == 50 * r.n_pos and r.n_pos >= SG.MIN_POSITIVES
            assert "duration_s >= 8 s only" in r.notes and "prevalence 0.0200" in r.notes
    assert "ci permutations=4" in out["S64_pos_sex_F"][0].notes
    assert "native source mix" in out["S64_within_sex_M"][0].notes
    # Male positives were given a larger signal: found more often against the same negatives.
    assert out["S64_pos_sex_M"][0].value > out["S64_pos_sex_F"][0].value
    # The 40 unknown ages hold too few long positives: skipped and recorded, not reported.
    unknown = [s for s in skipped if s["eval_set"] == "S64_pos_age_unknown"]
    assert unknown and unknown[0]["n_pos"] < SG.MIN_POSITIVES and "min_positives=5" in unknown[0]["reason"]
    assert "S64_pos_age_unknown" not in out


def test_frames_are_long_records_at_two_percent(fold):
    long = _long(fold)
    st = next(s for s in SG.strata(long) if s.eval_set == "S64_within_sex_F")
    frames = D.fixed_prevalence_frames(long, st.pos_mask, st.neg_mask, seed=D.set_seed(3, st.eval_set),
                                       neg_strata=U.SOURCE_CODE)
    assert len(frames) == D.N_REPLICATES
    for f in frames:
        assert (f["duration_s"] >= 8).all() and (f["sex"] == "Female").all()
        assert f["label"].mean() == pytest.approx(0.02, abs=1e-12)


def test_scores_equal_duration_summarise(fold):
    """Same construction, same seeds: the S6.4 numbers are what duration.summarise gives."""
    out, _ = SG.subgroup_sets(fold, seed=5, **KW)
    long = _long(fold)
    st = next(s for s in SG.strata(long) if s.eval_set == "S64_pos_age_40to60")
    cons = D.construct(long, st.pos_mask, st.neg_mask, neg_strata="source")
    ref = D.summarise(long, cons, "n", frame_seed=D.set_seed(5, st.eval_set), seed=5, **KW)
    got = out["S64_pos_age_40to60"]
    assert [(r.value, r.ci_low, r.ci_high) for r in got] == [(r.value, r.ci_low, r.ci_high) for r in ref]


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="age_band"):
        SG.subgroup_sets(pd.DataFrame({"record": [], "source": [], "label": [], "score": [], "duration_s": [],
                                       "sex": []}))


def test_no_long_records_is_a_recorded_skip(fold):
    short = fold.assign(duration_s=7.34)
    out, skipped = SG.subgroup_sets(short, **KW)
    assert out == {} and "no record with duration_s >= 8" in skipped[0]["reason"]


def test_is_subgroup_set():
    assert SG.is_subgroup_set("S64_within_sex_F") and not SG.is_subgroup_set("S66_all")
