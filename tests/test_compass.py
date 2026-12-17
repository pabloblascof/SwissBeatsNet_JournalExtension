"""The compass battery (P2-P5, P1 hook) on a synthetic fold.

The synthetic world plants what each proxy is supposed to detect: abnormal
positives score higher than near-normal ones (P2 gap > 0), PTB-XL negatives
score lower than CODE negatives (P3 easy > hard), source is linearly encoded
in the features (P4 probe >> chance), and one stratum is deliberately bad
(P5 worst << mean). Bootstrap counts are small for speed; the defaults are
1000x and tested only for being the default.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.compass import battery, p2_near_normal, p3_hard_negatives, p4_probes, p5_worst_group
from src.eval import metrics as M
from src.eval.report import ScalarResult

N_BOOT = 20
#: Point-estimate permutations for the tests; the default 10**4 is asserted separately.
PERM = 100


def synthetic_fold(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.7, 0.05, 0.25])
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0,
                     (rng.random(n) < 0.08).astype(int)))
    six = np.where(rng.random(n) < 0.5, 1.0, 0.0)
    six[source == "SaMi-Trop"] = np.nan          # no six-label annotation there
    normal_ecg = np.where(rng.random(n) < 0.5, 1.0, 0.0)
    age_band = rng.choice(["<40", "40-60", ">60"], size=n)
    sex = rng.choice(["Male", "Female"], size=n)
    fs = np.where(source == "PTB-XL", 500, 400)
    duration = np.where(source == "PTB-XL", 10.0, rng.choice([7.3, 10.2], size=n))
    df = pd.DataFrame({
        "record": [f"r{i}" for i in range(n)],
        "patient_key": [f"p{i}" for i in range(n)],
        "source": source, "label": label.astype(float), "near_normal_six": six,
        "normal_ecg": normal_ecg, "age_band": age_band, "sex": sex, "fs": fs,
        "duration_s": duration, "outer_fold": 0, "inner_fold": -1,
    })
    # Scores: label signal, stronger for abnormal positives, PTB-XL negatives
    # pushed down, one stratum broken.
    score = rng.standard_normal(n) + 1.5 * label
    score += 1.0 * (label == 1) * (six == 0.0)
    score -= 1.5 * (source == "PTB-XL")
    bad = (source == "CODE-15%") & (age_band == ">60") & (sex == "Male")
    score[bad & (label == 1)] -= 3.0
    return df, score


@pytest.fixture(scope="module")
def world():
    return synthetic_fold()


# --- P2 --------------------------------------------------------------------


def test_p2_partition_masks(world):
    df, _ = world
    part = p2_near_normal.partition(df, "six")
    c = part.counts()
    assert c["n_unpartitioned_pos"] == int((df.source == "SaMi-Trop").sum())
    assert not (part.near_normal_pos & part.abnormal_pos).any()
    assert not (part.negative & (part.near_normal_pos | part.abnormal_pos)).any()
    assert part.eval_near_normal.sum() == c["n_neg"] + c["n_near_normal_pos"]
    with pytest.raises(ValueError):
        p2_near_normal.partition(df, "seven")


def test_p2_frames_share_negatives_and_gap_is_positive(world):
    df, score = world
    out = p2_near_normal.frames(df, score, "six", n_bootstrap=N_BOOT, point_permutations=PERM)
    near, abn, gap = out["P2_near_normal"], out["P2_abnormal"], out["P2_gap"]
    assert set(near[near.label == 0].record) == set(abn[abn.label == 0].record)
    assert not set(near[near.label == 1].record) & set(abn[abn.label == 1].record)
    assert isinstance(gap, ScalarResult) and gap.metric == "delta_tpr_at_5"
    assert gap.value > 0 and gap.ci_low <= gap.value <= gap.ci_high
    n_eq = min(int(near.label.sum()), int(abn.label.sum()))
    assert gap.extra["n_eq"] == n_eq and gap.n_pos == 2 * n_eq
    assert "equalised" in gap.notes and "auroc_gap=" in gap.notes
    # With equal subgroup sizes no subsampling happens and the gap is the plain difference.
    df_eq = df.copy()
    pos_near = df_eq.index[(df_eq.label == 1) & (df_eq.near_normal_six == 1.0)]
    pos_abn = df_eq.index[(df_eq.label == 1) & (df_eq.near_normal_six == 0.0)]
    k = min(len(pos_near), len(pos_abn))
    drop = list(pos_near[k:]) + list(pos_abn[k:])
    df_eq = df_eq.drop(index=drop).reset_index(drop=True)
    s_eq = np.delete(score, drop)
    out_eq = p2_near_normal.frames(df_eq, s_eq, "six", n_bootstrap=N_BOOT, point_permutations=PERM)
    ne, ab, g = out_eq["P2_near_normal"], out_eq["P2_abnormal"], out_eq["P2_gap"]
    assert g.extra["n_point_subsamples"] == 1
    assert g.value == pytest.approx(M.challenge_score(ab.label, ab.score, num_permutations=PERM)
                                    - M.challenge_score(ne.label, ne.score, num_permutations=PERM))
    outn = p2_near_normal.frames(df, score, "normal_ecg", n_bootstrap=N_BOOT, point_permutations=PERM)
    assert {"P2n_near_normal", "P2n_abnormal", "P2n_gap"} <= set(outn)
    # normal_ecg partitions SaMi-Trop too
    assert len(outn["P2n_near_normal"]) + len(outn["P2n_abnormal"]) > len(near) + len(abn)


def test_p2_gap_unbiased_when_subgroups_share_a_distribution():
    """True gap 0 with 1000 near-normal vs 400 abnormal positives: the CI must cover 0.

    Without equalising, the arm with more positives scores lower for a
    threshold reason alone (raw gap +0.05 with an interval excluding zero).
    """
    rng = np.random.default_rng(7)
    n_neg, n_near, n_abn = 20000, 1000, 400
    n = n_neg + n_near + n_abn
    label = np.r_[np.zeros(n_neg), np.ones(n_near + n_abn)]
    six = np.r_[np.full(n_neg, 1.0), np.ones(n_near), np.zeros(n_abn)]
    df = pd.DataFrame({"record": [f"r{i}" for i in range(n)], "source": "CODE-15%",
                       "label": label, "near_normal_six": six})
    score = rng.standard_normal(n) + 1.0 * label       # same distribution for both subgroups
    out = p2_near_normal.frames(df, score, "six", n_bootstrap=200, seed=3,
                                point_permutations=PERM, n_point_subsamples=5)
    gap = out["P2_gap"]
    assert gap.ci_low <= 0.0 <= gap.ci_high, (gap.value, gap.ci_low, gap.ci_high)
    assert abs(gap.value) < 0.05
    assert abs(gap.extra["auroc_gap"]) < 0.03


def test_p2_too_few_positives_omits_subgroup(world):
    df, score = world
    df2 = df.copy()
    df2.loc[(df2.label == 1) & (df2.near_normal_six == 1.0), "near_normal_six"] = 0.0
    out = p2_near_normal.frames(df2, score, "six", n_bootstrap=5)
    assert "P2_near_normal" not in out and "P2_gap" not in out and "P2_abnormal" in out


# --- P3 --------------------------------------------------------------------


def test_p3_build_prevalence_and_replicates(world):
    df, score = world
    frames = p3_hard_negatives.build(df, score, 0.3, "code", n_replicates=3, seed=1)
    assert len(frames) == 3
    n_pos = int((df.label == 1).sum())
    for f in frames:
        assert int(f.label.sum()) == n_pos                       # every positive kept
        assert set(f[f.label == 0].source) == {"CODE-15%"}
        assert f.attrs["achieved_prevalence"] == pytest.approx(0.3, abs=0.002)
        assert f.attrs["short"] is False
    assert set(frames[0][frames[0].label == 0].record) != set(frames[1][frames[1].label == 0].record)
    assert p3_hard_negatives.n_negatives_for(100, 0.02) == 4900
    assert p3_hard_negatives.build(df[df.source != "PTB-XL"], score[df.source != "PTB-XL"],
                                   0.3, "ptbxl") == []


def test_p3_short_supply_holds_prevalence_by_subsampling_positives(world):
    df, score = world
    frames = p3_hard_negatives.build(df, score, 0.02, "code", n_replicates=3)
    n_pos_all = int((df.label == 1).sum())
    n_neg_code = int(((df.label == 0) & (df.source == "CODE-15%")).sum())
    for f in frames:
        a = f.attrs
        assert a["short"] is True
        assert a["n_pos"] == p3_hard_negatives.n_positives_for(n_neg_code, 0.02) < n_pos_all
        # negatives used in full, up to the rounding of the prevalence ratio
        assert a["n_neg"] == min(n_neg_code, p3_hard_negatives.n_negatives_for(a["n_pos"], 0.02))
        assert n_neg_code - a["n_neg"] < 1 / 0.02
        assert a["achieved_prevalence"] == pytest.approx(0.02, abs=0.002)
    # positives differ between replicates, so the frames are not copies
    assert set(frames[0][frames[0].label == 1].record) != set(frames[1][frames[1].label == 1].record)
    res = p3_hard_negatives.summarise(frames, n_bootstrap=N_BOOT, point_permutations=PERM)
    assert "SHORT" in res["P3_hard_negatives"][0].notes
    assert "positives subsampled" in res["P3_hard_negatives"][0].notes


def test_p3_exhausted_negatives_collapse_to_one_replicate(world):
    df, score = world
    n_pos = int((df.label == 1).sum())
    n_neg = int(((df.label == 0) & (df.source == "PTB-XL")).sum())
    prev = n_pos / (n_pos + n_neg)                          # every positive, every negative
    frames = p3_hard_negatives.build(df, score, prev, "ptbxl", n_replicates=4)
    assert len(frames) == 1 and frames[0].attrs["collapsed_replicates"] == 4
    assert frames[0].attrs["short"] is False
    res = p3_hard_negatives.summarise([], frames, n_bootstrap=N_BOOT, point_permutations=PERM)
    assert "collapsed to 1" in res["P3_easy_negatives"][0].notes and "P3_gap" not in res


def test_p3_build_arms_shares_positives_and_gap_covers_zero_when_negatives_match():
    """Identical negative distributions in CODE and PTB-XL, PTB-XL short: gap CI covers 0.

    Before the fix the short arm kept every positive and ran at ~25%
    prevalence against ~2% for the other, giving a gap of -0.10 with an
    interval excluding zero on exactly this setup.
    """
    rng = np.random.default_rng(11)
    n_pos, n_code, n_ptb = 600, 12000, 500
    n = n_pos + n_code + n_ptb
    source = np.r_[np.full(n_pos, "CODE-15%"), np.full(n_code, "CODE-15%"), np.full(n_ptb, "PTB-XL")]
    label = np.r_[np.ones(n_pos), np.zeros(n_code + n_ptb)]
    df = pd.DataFrame({"record": [f"r{i}" for i in range(n)], "source": source, "label": label})
    score = rng.standard_normal(n) + 1.5 * label
    arms = p3_hard_negatives.build_arms(df, score, 0.05, ("code", "ptbxl"), n_replicates=4, seed=2)
    assert set(arms) == {"hard", "easy"}
    n_take = p3_hard_negatives.n_positives_for(n_ptb, 0.05)
    for r in range(4):
        h, e = arms["hard"][r], arms["easy"][r]
        assert set(h[h.label == 1].record) == set(e[e.label == 1].record)   # shared positives
        assert h.attrs["n_pos"] == e.attrs["n_pos"] == n_take
        assert h.attrs["achieved_prevalence"] == pytest.approx(e.attrs["achieved_prevalence"], abs=1e-3)
        assert h.attrs["achieved_prevalence"] == pytest.approx(0.05, abs=2e-3)
    assert e.attrs["short"] is True and h.attrs["short"] is True
    res = p3_hard_negatives.summarise(arms["hard"], arms["easy"], n_bootstrap=200, seed=5,
                                      point_permutations=PERM)
    gap = res["P3_gap"][0]
    assert gap.ci_low <= 0.0 <= gap.ci_high, (gap.value, gap.ci_low, gap.ci_high)
    assert abs(gap.value) < 0.08


def test_p3_gap_refused_when_prevalences_differ(world):
    df, score = world
    pos = np.flatnonzero(df.label.to_numpy() == 1.0)      # row positions in df
    easy = p3_hard_negatives.build(df, score, 0.3, "ptbxl", 2, seed=0, positives=[pos, pos])
    hard = p3_hard_negatives.build(df, score, 0.4, "code", 2, seed=0, positives=[pos, pos])
    res = p3_hard_negatives.summarise(hard, easy, n_bootstrap=5, point_permutations=PERM)
    assert "P3_gap" not in res and {"P3_hard_negatives", "P3_easy_negatives"} <= set(res)
    short_easy = p3_hard_negatives.build(df, score, 0.02, "ptbxl", 2, seed=9)   # subsampled positives
    assert short_easy[0].attrs["n_pos"] < len(pos)
    with pytest.raises(ValueError, match="same positives"):
        p3_hard_negatives.summarise(hard, short_easy, n_bootstrap=2, point_permutations=PERM)


def test_p3_summarise_easy_minus_hard(world):
    df, score = world
    arms = p3_hard_negatives.build_arms(df, score, 0.4, ("code", "ptbxl"), 3, seed=0)
    hard, easy = arms["hard"], arms["easy"]
    res = p3_hard_negatives.summarise(hard, easy, n_bootstrap=N_BOOT, point_permutations=PERM)
    assert {"P3_hard_negatives", "P3_easy_negatives", "P3_gap"} == set(res)
    h = {r.metric: r for r in res["P3_hard_negatives"]}
    e = {r.metric: r for r in res["P3_easy_negatives"]}
    assert set(h) == {"tpr_at_5", "auroc"}
    assert e["auroc"].value > h["auroc"].value      # PTB-XL negatives are the easy ones
    gap = res["P3_gap"][0]
    assert gap.metric == "delta_tpr_at_5"
    assert gap.value == pytest.approx(e["tpr_at_5"].value - h["tpr_at_5"].value)
    assert gap.ci_low <= gap.value <= gap.ci_high
    for r in list(res["P3_hard_negatives"]) + list(res["P3_easy_negatives"]):
        assert r.ci_low <= r.value <= r.ci_high
        assert "3 replicates" in r.notes and f"point permutations={PERM}" in r.notes


# --- P4 --------------------------------------------------------------------


def test_p4_probe_finds_planted_source_and_reports_chance(world):
    df, _ = world
    n = len(df)
    rng = np.random.default_rng(0)
    feats = rng.standard_normal((n, 12, 32)).astype(np.float32)
    offsets = {"CODE-15%": 0, "SaMi-Trop": 8, "PTB-XL": 16}
    for s, o in offsets.items():
        feats[(df.source == s).to_numpy(), :, o:o + 8] += 2.0
    train = np.arange(n) % 3 != 0
    test = ~train
    out = p4_probes.run(feats, df, train, test, seed=0, n_bootstrap=N_BOOT, max_train=500)
    assert set(out) == {"P4_probe_source", "P4_probe_fs", "P4_probe_duration"}
    src = out["P4_probe_source"]
    assert src.balanced_accuracy > 0.9
    assert src.chance_majority == pytest.approx(1 / 3)
    assert 0.15 < src.chance_shuffled < 0.55
    assert src.ci_low <= src.balanced_accuracy <= src.ci_high
    sc = src.as_scalar()
    assert sc.metric == "balanced_accuracy" and "chance_majority" in sc.notes
    assert out["P4_probe_fs"].classes_test == ["400", "500"]
    with pytest.raises(ValueError, match="leakage"):
        p4_probes.run(feats, df, train, train, seed=0, n_bootstrap=2)


def test_p4_single_class_target_skipped(world):
    df, _ = world
    sub = df[df.source == "CODE-15%"].reset_index(drop=True)
    feats = np.zeros((len(sub), 12, 8), dtype=np.float32)
    mask = np.arange(len(sub)) % 2 == 0
    out = p4_probes.run(feats, sub, mask, ~mask, targets=("source", "fs"), n_bootstrap=2)
    assert out == {}


def test_p4_majority_floor_is_not_truncated_to_the_test_dtype():
    """The constant majority prediction must be compared as full strings.

    ``np.full(n, majority, dtype=y_test.dtype)`` truncates a training majority
    longer than the test array's fixed-width dtype; here ``"abX"`` would
    become ``"ab"`` and spuriously match a test class (floor 0.5 instead of 0).
    """
    rng = np.random.default_rng(0)
    x_tr = rng.standard_normal((40, 4)).astype(np.float32)
    y_tr = np.array(["abX"] * 30 + ["cd"] * 10)
    x_te = rng.standard_normal((20, 4)).astype(np.float32)
    y_te = np.array(["ab"] * 10 + ["cd"] * 10)               # dtype <U2
    assert y_te.dtype.itemsize < np.array(["abX"]).dtype.itemsize
    res = p4_probes.probe(x_tr, y_tr, x_te, y_te, target="source", n_bootstrap=3)
    assert res.chance_majority == pytest.approx(0.0)
    y_te2 = np.array(["abX"] * 10 + ["cd"] * 10)
    res2 = p4_probes.probe(x_tr, y_tr, x_te, y_te2, target="source", n_bootstrap=3)
    assert res2.chance_majority == pytest.approx(0.5)


def test_p4_balanced_accuracy():
    y = np.array(["a", "a", "b", "b", "b"])
    assert p4_probes.balanced_accuracy(y, np.array(["a", "b", "b", "b", "b"])) == pytest.approx(0.75)
    feats = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    lm = p4_probes.lead_mean_features(feats, np.array([1, 0]))
    assert np.allclose(lm[0], feats[1].mean(0)) and np.allclose(lm[1], feats[0].mean(0))


# --- P5 --------------------------------------------------------------------


def test_p5_groups_and_worst(world):
    df, score = world
    grp = p5_worst_group.groups(df)
    assert grp[0].count("|") == 2                       # abnormality|age_band|sex -- no source
    assert not any(g.startswith(("CODE", "SaMi", "PTB")) for g in grp)
    assert set(g.split("|")[0] for g in grp) == {"near_normal", "abnormal", "unknown"}
    res = p5_worst_group.worst(df.label.to_numpy(), score, grp, n_bootstrap=N_BOOT, point_permutations=PERM)
    assert set(res) == {"P5_worst_group", "P5_mean_group", "P5_gap"}
    w, m, g = res["P5_worst_group"], res["P5_mean_group"], res["P5_gap"]
    assert w.value <= m.value
    assert g.value == pytest.approx(m.value - w.value)
    assert w.extra["worst_group"].endswith("|>60|Male")
    assert "worst_group=" in w.notes and "lacking negatives" in w.notes
    # SaMi-Trop positives have no six-label flag -> 'unknown' strata hold no negatives -> excluded
    assert w.extra["eligibility"]["n_too_few_negatives"] == 6
    assert not any(k.startswith("unknown|") for k in w.extra["per_group"])
    for r in (w, m, g):
        assert r.ci_low <= r.value <= r.ci_high or np.isnan(r.ci_low)


def test_p5_all_positive_group_is_never_the_worst():
    """TPR@5% on an all-positive group is 0.05 by construction; it must not be scored.

    A perfect ranker on the mixed groups plus one all-positive stratum used
    to report P5_worst_group=0.05 for that stratum.
    """
    rng = np.random.default_rng(0)
    one_in_twenty = [1] + [0] * 19                                  # 5% prevalence: capacity = positives
    labels = np.r_[np.tile(one_in_twenty, 10), np.tile(one_in_twenty, 10), np.ones(60)].astype(float)
    grp = np.r_[np.full(200, "abnormal|<40|Male"), np.full(200, "near_normal|>60|Female"),
                np.full(60, "unknown|>60|Male")]
    scores = labels + 0.01 * rng.standard_normal(len(labels))     # perfect ranker
    res = p5_worst_group.worst(labels, scores, grp, n_bootstrap=5, point_permutations=PERM)
    assert res["P5_worst_group"].extra["worst_group"] != "unknown|>60|Male"
    assert res["P5_worst_group"].value == pytest.approx(1.0)
    assert res["P5_gap"].value == pytest.approx(0.0)
    assert "1 lacking negatives" in res["P5_worst_group"].notes
    mask, counts = p5_worst_group.eligible_mask(labels, grp)
    assert counts == {"n_groups": 3, "n_eligible": 2, "n_too_few_positives": 0, "n_too_few_negatives": 1}
    assert mask.sum() == 400
    # only the degenerate group -> nothing to report
    assert p5_worst_group.worst(np.ones(60), scores[-60:], grp[-60:], n_bootstrap=2) == {}


def test_p5_min_positives_excludes_small_groups():
    labels = np.array([1, 0, 0, 0] * 5 + [1, 0])
    scores = np.arange(len(labels), dtype=float)
    grp = np.array(["big"] * 20 + ["tiny"] * 2)
    res = p5_worst_group.worst(labels, scores, grp, min_positives=5, n_bootstrap=3, point_permutations=PERM)
    assert res["P5_worst_group"].extra["worst_group"] == "big"
    assert "1 excluded" in res["P5_worst_group"].notes
    assert p5_worst_group.worst(labels, scores, grp, min_positives=50, n_bootstrap=3) == {}


# --- battery ---------------------------------------------------------------


def test_run_battery_returns_registry_ready_dict(world, tmp_path):
    df, score = world
    scores_by_record = pd.Series(score, index=df.record)
    n = len(df)
    feats = np.random.default_rng(1).standard_normal((n, 12, 16)).astype(np.float32)
    feats[(df.source == "PTB-XL").to_numpy(), :, :4] += 3.0
    inner = np.zeros(n, dtype=bool)  # no training pool in this world -> P4 skipped
    out = battery.run_battery(tmp_path, df, scores_by_record, feats, inner,
                              n_bootstrap=N_BOOT, p3_replicates=2, p3_prevalence=0.4,
                              point_permutations=PERM)
    expected = {"outer_fold_all", "cohort_code15", "P2_near_normal", "P2_abnormal", "P2_gap",
                "P2n_near_normal", "P2n_abnormal", "P2n_gap", "P3_hard_negatives",
                "P3_easy_negatives", "P3_gap", "P3_hard_negatives_r0", "P3_easy_negatives_r1",
                "P5_worst_group", "P5_mean_group", "P5_gap"}
    assert expected <= set(out)
    assert "cohort_ptbxl" not in out and "cohort_samitrop" not in out   # single-class
    assert "P4_probe_source" not in out
    assert list(out["outer_fold_all"].columns[:5]) == ["record", "patient_key", "source", "label", "score"]
    assert len(out["outer_fold_all"]) == n
    for k, v in out.items():
        assert isinstance(v, (pd.DataFrame, ScalarResult, list)), k


def test_run_battery_with_probe_pool(world, tmp_path):
    df, score = world
    n = len(df)
    test_rows = np.arange(n) % 4 == 0
    scores_by_record = pd.Series(score[test_rows], index=df.record[test_rows])
    feats = np.random.default_rng(1).standard_normal((n, 12, 16)).astype(np.float32)
    feats[(df.source == "PTB-XL").to_numpy(), :, :4] += 3.0
    out = battery.run_battery(tmp_path, df, scores_by_record, feats, ~test_rows,
                              n_bootstrap=5, p3_replicates=1, p3_prevalence=0.2,
                              p4_max_train=300, proxies=("P4",))
    assert {"P4_probe_source", "P4_probe_fs", "P4_probe_duration"} <= set(out)
    assert out["P4_probe_fs"].value > 0.9
    assert len(out["outer_fold_all"]) == int(test_rows.sum())


def test_eval_frame_drops_unlabelled_and_unscored(world):
    df, score = world
    df2 = df.copy()
    df2.loc[0, "label"] = np.nan
    s = pd.Series(score[:100], index=df2.record[:100])
    f = battery.eval_frame(df2, s)
    assert len(f) == 99 and f.row.min() == 1 and f.label.dtype.kind == "i"
    with pytest.raises(ValueError, match="duplicate"):
        battery.eval_frame(df2, pd.Series([0.0, 1.0], index=["r1", "r1"]))


def test_run_p1_hook(world):
    df, score = world
    rng = np.random.default_rng(0)
    base = df[["record", "patient_key", "source", "label"]].copy()
    base["clean_score"] = score
    frames = {}
    for tier, noise in ((1, 0.5), (2, 3.0)):
        f = base.copy()
        f["score"] = score + noise * rng.standard_normal(len(df))
        frames[f"P1_powerline_s{tier}"] = f
    out = battery.run_p1(frames, n_bootstrap=N_BOOT)
    assert set(out) == {"P1_powerline_s1", "P1_powerline_s2", "P1_powerline_s1__delta",
                        "P1_powerline_s2__delta", "P1_worst"}
    assert out["P1_powerline_s2__delta"].value > out["P1_powerline_s1__delta"].value
    assert out["P1_worst"].notes.endswith("P1_powerline_s2")
    with pytest.raises(ValueError, match="P1_"):
        battery.run_p1({"corrupt": frames["P1_powerline_s1"]}, n_bootstrap=2)


def test_default_bootstrap_is_1000_and_point_permutations_official():
    import inspect
    assert M.N_BOOTSTRAP == 1000
    for fn in (p2_near_normal.frames, p3_hard_negatives.summarise, p5_worst_group.worst,
               battery.run_battery):
        assert inspect.signature(fn).parameters["point_permutations"].default == 10**4
