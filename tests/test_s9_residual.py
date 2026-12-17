"""S9.residual: the pure pieces of scripts/experiments/s9_residual.py on synthetic inputs.

* the band fraction of a raw record, on sines of known power;
* per-lead logits whose mean reproduces ``predict_head`` exactly, on a tiny fake head;
* the TPR@5% construction, equal to ``src.eval.report.metric_with_ci`` (the registered path);
* the logistic stacking pipeline and its imputation, on synthetic data;
* the fold-clustered paired difference and the band sample.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.experiments import s9_residual as S
from src.eval import metrics as M
from src.eval import report as REP


# --- (2) band fractions ------------------------------------------------------


def _record(freqs_amps, fs=400.0, seconds=10.24, n_leads=12, flat=()):
    t = np.arange(int(round(seconds * fs))) / fs
    x = np.zeros((t.size, n_leads))
    for f0, a in freqs_amps:
        x += a * np.sin(2 * np.pi * f0 * t)[:, None]
    for i in flat:
        x[:, i] = 0.0
    return x


def test_band_fraction_of_a_70hz_sine():
    a = 0.1
    out = S.band_fractions(_record([(5.0, 1.0), (70.0, a)]), 400.0)
    expected = (a ** 2 / 2) / (0.5 + a ** 2 / 2)  # sine power is A^2 / 2
    assert out["share_40_100"] == pytest.approx(expected, rel=0.02)
    assert out["share_16_40"] < 1e-4
    # 70 Hz is not a mains harmonic, so the line-free fraction keeps it
    assert out["share_40_100_hf"] == pytest.approx(expected, rel=0.02)
    assert out["n_live"] == 12


def test_band_fraction_mains_line_is_removed_by_the_harmonic_free_variant():
    out = S.band_fractions(_record([(5.0, 1.0), (60.0, 0.1)]), 400.0)
    assert out["share_40_100"] == pytest.approx(0.005 / 0.505, rel=0.02)
    assert out["share_40_100_hf"] < 1e-4
    assert out["pl60_ratio_db"] > 30.0


def test_band_fraction_16_40_band_and_flat_leads():
    with_flat = S.band_fractions(_record([(5.0, 1.0), (25.0, 0.2)], flat=(3, 7)), 400.0)
    without = S.band_fractions(_record([(5.0, 1.0), (25.0, 0.2)]), 400.0)
    assert with_flat["n_live"] == 10
    assert with_flat["share_16_40"] == pytest.approx(0.02 / 0.52, rel=0.02)
    assert with_flat["share_16_40"] == pytest.approx(without["share_16_40"], rel=1e-9)  # flat leads are dropped


def test_band_fraction_uses_the_first_7_seconds_and_ignores_nan():
    x = _record([(5.0, 1.0)])
    late = x.copy()
    late[int(7.5 * 400):] += 0.5 * np.sin(2 * np.pi * 70 * np.arange(late.shape[0] - int(7.5 * 400)) / 400)[:, None]
    assert S.band_fractions(late, 400.0)["share_40_100"] == pytest.approx(S.band_fractions(x, 400.0)["share_40_100"])
    x[10, 2] = np.nan
    assert math.isfinite(S.band_fractions(x, 400.0)["share_40_100"])


# --- (1) per-lead logits ---------------------------------------------------------


def _tiny_head(seed=0, emb_dim=8):
    from src.models.heads import EnsembleHead

    torch.manual_seed(seed)
    return EnsembleHead(n_leads=12, emb_dim=emb_dim, kind="non_linear").eval()


def test_per_lead_mean_reproduces_predict_head():
    from src.train.head import predict_head

    head = _tiny_head()
    feats = np.random.default_rng(0).standard_normal((9000, 12, 8)).astype(np.float32)  # > 2 blocks of 4096
    leads, mean = S.per_lead_logits(head, feats)
    ref = predict_head(head, feats)
    assert leads.shape == (9000, 12) and mean.dtype == np.float32
    assert np.array_equal(mean, ref)  # bit for bit: the same blocks and the same torch mean
    assert np.allclose(leads.mean(axis=1), ref, atol=1e-6)
    with torch.no_grad():  # lead j's logit is lead j's own head on lead j's feature
        manual = head.leads[2](torch.from_numpy(feats[:5, 2, :])).numpy().ravel()
    assert np.allclose(leads[:5, 2], manual, atol=1e-6)


def test_load_head_round_trips_save_head(tmp_path):
    from src.run import save_head

    head = _tiny_head(seed=3)
    save_head(tmp_path, head, "non_linear", "cls")
    back = S.load_head(tmp_path)
    x = np.random.default_rng(1).standard_normal((50, 12, 8)).astype(np.float32)
    assert np.array_equal(S.per_lead_logits(back, x)[0], S.per_lead_logits(head, x)[0])


# --- (1) TPR@5% construction ------------------------------------------------------


def test_tpr_with_ci_equals_the_registered_construction():
    rng = np.random.default_rng(5)
    n = 3000
    y = (rng.random(n) < 0.03).astype(float)
    s = rng.standard_normal(n) + 1.2 * y
    v, lo, hi, _ = S.tpr_with_ci(y, s, seed=2, n_bootstrap=60)
    iv, _note = REP.metric_with_ci("tpr_at_5", y, s, n_bootstrap=60, seed=2, ci_permutations=16,
                                   point_permutations=1000)
    assert (v, lo, hi) == (iv.value, iv.ci_low, iv.ci_high)
    assert lo <= v <= hi


def test_tpr_with_ci_handles_ties_like_the_official_scorer():
    y = np.array([1.0, 0.0] * 50 + [0.0] * 300)
    s = np.concatenate([np.full(100, 2.0), np.random.default_rng(0).standard_normal(300)])  # a mixed tie at the cut
    v, *_ = S.tpr_with_ci(y, s, seed=0, n_bootstrap=5)
    assert v == pytest.approx(M.challenge_score(y, s, num_permutations=1000))


# --- (3) stacking ------------------------------------------------------------------


def test_fit_stack_adds_an_informative_block_and_is_deterministic():
    rng = np.random.default_rng(0)

    def draw(n):
        x1, x2 = rng.standard_normal(n), rng.standard_normal(n)
        y = (rng.random(n) < 1 / (1 + np.exp(-(-3 + 1.0 * x1 + 1.0 * x2)))).astype(int)
        return np.column_stack([x1]), np.column_stack([x2, rng.standard_normal(n)]), y

    b_tr, r_tr, y_tr = draw(20000)
    b_ev, r_ev, y_ev = draw(20000)
    base, info = S.fit_stack(b_tr, y_tr, b_ev)
    plus, _ = S.fit_stack(np.hstack([b_tr, r_tr]), y_tr, np.hstack([b_ev, r_ev]), clip_cols=[1, 2], clip=5.0)
    assert info["converged"] and info["n_train"] == 20000
    assert M.auroc(y_ev, plus) > M.auroc(y_ev, base) + 0.05
    again, _ = S.fit_stack(np.hstack([b_tr, r_tr]), y_tr, np.hstack([b_ev, r_ev]), clip_cols=[1, 2], clip=5.0)
    assert np.array_equal(plus, again)
    # a pure-noise block leaves the base ranking essentially unchanged
    noise, _ = S.fit_stack(np.hstack([b_tr, r_tr[:, 1:]]), y_tr, np.hstack([b_ev, r_ev[:, 1:]]))
    assert abs(M.auroc(y_ev, noise) - M.auroc(y_ev, base)) < 0.01
    with pytest.raises(ValueError):
        S.fit_stack(np.array([[np.nan], [1.0]]), np.array([0, 1]), np.array([[0.0]]))


def test_rhythm_design_imputes_training_medians_and_flags_missing():
    raw = np.array([[1.0, np.nan], [3.0, 10.0], [np.nan, 30.0]])
    X, med = S.rhythm_design(raw)
    assert np.allclose(med, [2.0, 20.0])
    assert np.allclose(X, [[1, 20, 0, 1], [3, 10, 0, 0], [2, 30, 1, 0]])
    X2, med2 = S.rhythm_design(np.array([[np.nan, np.nan]]), med)  # evaluation rows reuse the training medians
    assert np.allclose(X2, [[2, 20, 1, 1]]) and med2 is med


def test_demographic_columns_clip_age_and_code_sex():
    d = S.demographic_columns(np.array([45.0, 300.0, -1.0]), np.array(["Male", "Female", "x"], dtype=object))
    assert np.allclose(d, [[45, 1], [90, -1], [0, 0]])


# --- summaries and sampling ------------------------------------------------------------


def test_fold_clustered_pairs_by_fold_and_seed():
    a = {(k, s): 0.2 + 0.01 * k + 0.001 * s for k in S.FOLDS for s in S.SEEDS}
    b = {(k, s): 0.1 + 0.01 * k for k in S.FOLDS for s in S.SEEDS}
    c = S.fold_clustered(a, b)
    assert c["mean"] == pytest.approx(0.101)
    assert c["n_positive_folds"] == 5 and c["n_folds"] == 5
    assert S.fold_clustered({(0, 0): 1.0}) is None
    assert S.seed_means(a)[2] == pytest.approx(0.221)


def test_band_sample_is_seeded_and_respects_the_ratios():
    rng = np.random.default_rng(0)
    rows = []
    for k in S.FOLDS:
        for fmt, (fs, n_samp, _r) in S.BAND_FORMATS.items():
            for i in range(400):
                rows.append({"record": f"code_15/{k}{fmt}{i}", "patient_key": f"p{k}{fmt}{i}", "source": "CODE-15%",
                             "label": float(i < 6), "normal_ecg": float(rng.random() < 0.5), "outer_fold": k,
                             "fs": fs, "n_samples": n_samp, "age": 50.0})
    rows.append({"record": "code_15/odd", "patient_key": "q", "source": "CODE-15%", "label": 1.0, "normal_ecg": 1.0,
                 "outer_fold": 0, "fs": 400, "n_samples": 4000, "age": 50.0})  # a non-canonical length: excluded
    meta = pd.DataFrame(rows)
    meta["row"] = np.arange(len(meta))
    a, b = S.band_sample(meta), S.band_sample(meta)
    assert a.equals(b)
    for fmt, (_fs, _n, ratio) in S.BAND_FORMATS.items():
        d = a[a["band_fmt"] == fmt]
        assert int((d["label"] == 1).sum()) == 6 * len(S.FOLDS)
        assert int((d["label"] == 0).sum()) == min(ratio * 6, 394) * len(S.FOLDS)
    assert "code_15/odd" not in set(a["record"])
