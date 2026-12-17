"""Tests of src/compass/dataset_shift.py (S9.shift) on synthetic data only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import signal as sps

from src.compass import dataset_shift as DS
from src.eval import metrics as M


# ---------------------------------------------------------------------------
# metadata helpers
# ---------------------------------------------------------------------------


def _meta(n_code: int = 400, seed: int = 0) -> pd.DataFrame:
    """A small metadata frame shaped like data/cache/metadata.parquet."""
    rng = np.random.default_rng(seed)
    rows = []
    # CODE-15%: 2 records per patient, ~10% positive patients, two formats
    for p in range(n_code // 2):
        pos = rng.random() < 0.1
        for j in range(2):
            ns = 2934 if rng.random() < (0.9 if pos else 0.6) else 4096
            rows.append(dict(record=f"code_15/{p}_{j}", source="CODE-15%", patient_key=f"code15:{p}",
                             age=float(rng.integers(20, 90)), sex="Female" if rng.random() < 0.6 else "Male",
                             chagas_raw=int(pos and j == 0), label_any_positive=float(pos), fs=400,
                             n_samples=ns, duration_s=ns / 400.0, outer_fold=p % 5,
                             RBBB=float(rng.random() < (0.2 if pos else 0.02)), normal_ecg=float(rng.random() < 0.4)))
    for p in range(60):
        ns = 2934 if p % 2 else 4096
        rows.append(dict(record=f"samitrop/{p}", source="SaMi-Trop", patient_key=f"samitrop:{p}", age=60.0,
                         sex="Female", chagas_raw=1, label_any_positive=1.0, fs=400, n_samples=ns,
                         duration_s=ns / 400.0, outer_fold=p % 5, RBBB=np.nan, normal_ecg=float(p % 5 == 0)))
    for p in range(80):
        rows.append(dict(record=f"ptbxl/{p}", source="PTB-XL", patient_key=f"ptbxl:{p}", age=300.0 if p == 0 else 55.0,
                         sex="Male", chagas_raw=0, label_any_positive=0.0, fs=500, n_samples=5000, duration_s=10.0,
                         outer_fold=p % 5, RBBB=float(p % 10 == 0), normal_ecg=float(p % 2 == 0)))
    df = pd.DataFrame(rows)
    for c in DS.CONDUCTION:
        if c not in df:
            df[c] = np.where(df["source"] == "SaMi-Trop", np.nan, 0.0)
    df["near_normal_six"] = np.where(df["source"] == "SaMi-Trop", np.nan, 1.0 - df["RBBB"].fillna(0))
    df["age_band"] = np.where(df["age"] < 40, "<40", np.where(df["age"] <= 60, "40-60", ">60"))
    return df


def test_recording_format():
    fmt = DS.recording_format([400, 400, 500, 400, 300], [2934, 4096, 5000, 3000, 3000])
    assert list(fmt) == ["7.3s", "10.2s", "10s", "other", "other"]


def test_annotate_and_cells():
    df = DS.annotate(_meta())
    assert {"row", "label", "fmt", "long", "cell"} <= set(df.columns)
    assert (df["row"].to_numpy() == np.arange(len(df))).all()
    assert set(df.loc[df.source == "PTB-XL", "cell"]) == {"PTB-XL|10s"}
    assert set(df.loc[df.source == "SaMi-Trop", "cell"]) == {"SaMi-Trop|7.3s", "SaMi-Trop|10.2s"}
    code = df[df.source == "CODE-15%"]
    assert set(code["cell"]) <= {"CODE-15%|7.3s|pos", "CODE-15%|7.3s|neg", "CODE-15%|10.2s|pos", "CODE-15%|10.2s|neg"}
    assert DS.cell_key("CODE-15%", "7.3s", 1) == "CODE-15%.7.3s.pos"
    assert DS.cell_key("PTB-XL", "10s", None) == "PTB-XL.10s"
    assert df.loc[df.fmt == "7.3s", "long"].eq(False).all() and df.loc[df.fmt == "10s", "long"].all()


def test_profile_stats_keys_metrics_values():
    df = DS.annotate(_meta())
    stats = DS.profile_stats(df)
    keys = {(s.key, s.metric) for s in stats}
    assert len(keys) == len(stats), "duplicate (key, metric)"
    for s in stats:
        assert M.is_descriptive_metric(s.metric)
        assert ":" not in s.key and " " not in s.key
    by = {(s.key, s.metric): s for s in stats}
    code = df[df.source == "CODE-15%"]
    s = by[("profile.prevalence.CODE-15%", "share")]
    assert M.share(s.values) == pytest.approx((code.label == 1).mean())
    assert len(s.groups) == len(s.values)
    assert M.count(by[("profile.records.PTB-XL.all", "count")].values) == 80
    assert M.count(by[("profile.patients.CODE-15%.all", "count")].values) == code.patient_key.nunique()
    assert M.mean(by[("profile.records_per_patient.CODE-15%.all", "mean")].values) == pytest.approx(2.0)
    # SaMi-Trop has no six-label annotation: no RBBB share for it, but a normal_ecg share
    assert ("profile.RBBB.SaMi-Trop.all", "share") not in by
    assert ("profile.normal_ecg.SaMi-Trop.all", "share") in by
    # label splits exist only where both labels occur
    assert ("profile.age.CODE-15%.pos", "mean") in by and ("profile.age.PTB-XL.pos", "mean") not in by
    assert ("profile.prevalence_by_age_sex.CODE-15%.>60.Female", "share") in by
    assert M.share(by[("profile.age_over_89.PTB-XL.all", "share")].values) == pytest.approx(1 / 80)


def test_cell_prevalence_score_is_cross_fitted():
    # fold 0 has a cell whose prevalence differs from the other folds: the score must not see it
    df = pd.DataFrame({"fmt": ["a"] * 10 + ["b"] * 10, "label": [1.0] * 5 + [0.0] * 5 + [0.0] * 10,
                       "outer_fold": [0] * 5 + [1] * 5 + [0, 1] * 5})
    score = DS.cell_prevalence_score(df, ["fmt"], prior_weight=0.0)
    # fold-0 'a' records (all positive) are scored with fold-1 'a' prevalence (0)
    assert np.allclose(score[:5], 0.0)
    # fold-1 'a' records scored with fold-0 'a' prevalence (1)
    assert np.allclose(score[5:10], 1.0)
    assert np.allclose(score[10:], 0.0)


def test_cell_prevalence_unseen_cell_falls_back_to_prior():
    df = pd.DataFrame({"fmt": ["a", "a", "b", "z"], "label": [1.0, 0.0, 1.0, 0.0], "outer_fold": [0, 1, 1, 0]})
    s = DS.cell_prevalence_score(df, ["fmt"], prior_weight=0.0)
    # record 3 (fold 0, cell 'z') has no 'z' in fold 1: falls back to fold 1's prevalence (1/2)
    assert s[3] == pytest.approx(0.5)


def test_sample_cells_one_record_per_patient_and_disjoint():
    df = DS.annotate(_meta(n_code=600))
    plan = {"CODE-15%|10.2s|neg": 50, "CODE-15%|7.3s|neg": 50, "PTB-XL|10s": 0}
    a = DS.sample_cells(df, plan, seed=3)
    b = DS.sample_cells(df, plan, seed=3)
    assert a["record"].tolist() == b["record"].tolist()
    assert not a["patient_key"].duplicated().any()
    assert (a.groupby("sample_cell").size() <= pd.Series({"CODE-15%|10.2s|neg": 50, "CODE-15%|7.3s|neg": 50,
                                                          "PTB-XL|10s": 80})).all()
    assert (a.loc[a.sample_cell == "PTB-XL|10s"].shape[0]) == 80
    assert (a["cell"] == a["sample_cell"]).all()
    c = DS.sample_cells(df, plan, seed=4)
    assert a["record"].tolist() != c["record"].tolist()


# ---------------------------------------------------------------------------
# spectral fingerprints
# ---------------------------------------------------------------------------


def _noise(fs: float, seconds: float, leads: int = 12, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.05, (int(fs * seconds), leads))


def test_line_ratio_detects_interference_and_notch():
    fs = 400.0
    t = np.arange(int(fs * 8)) / fs
    x = _noise(fs, 8) + 0.05 * np.sin(2 * np.pi * 60 * t)[:, None]
    f, p = DS.welch_psd(x, fs)
    assert DS.line_ratio_db(f, p.mean(1), 60.0) > 10
    assert abs(DS.line_ratio_db(f, p.mean(1), 50.0)) < 3
    b, a = sps.iirnotch(60.0, 5.0, fs=fs)
    y = sps.filtfilt(b, a, _noise(fs, 8, seed=1), axis=0)
    f, p = DS.welch_psd(y, fs)
    assert DS.line_ratio_db(f, p.mean(1), 60.0) < -3
    # above Nyquist -> NaN; a line close to Nyquist uses the truncated neighbourhood
    f, p = DS.welch_psd(_noise(100.0, 8), 100.0)
    assert np.isnan(DS.line_ratio_db(f, p.mean(1), 60.0))
    fs2 = 250.0
    t2 = np.arange(int(fs2 * 8)) / fs2
    f, p = DS.welch_psd(_noise(fs2, 8, seed=3) + 0.05 * np.sin(2 * np.pi * 120 * t2)[:, None], fs2)
    assert DS.line_ratio_db(f, p.mean(1), 120.0) > 10


def test_raw_features_amplitude_baseline_bandlimit():
    fs = 400.0
    t = np.arange(int(fs * 10)) / fs
    amp = np.linspace(0.5, 2.0, 12)
    x = amp[None, :] * np.sin(2 * np.pi * 10 * t)[:, None]
    feats, f, pm = DS.raw_features(x, fs, with_rr=False)
    assert feats["rms_I"] == pytest.approx(0.5 / np.sqrt(2), rel=0.02)
    assert feats["rms_V6"] == pytest.approx(2.0 / np.sqrt(2), rel=0.02)
    assert feats["window_s"] == pytest.approx(DS.RAW_WINDOW_S)
    assert feats["share_5_16"] > 0.99
    assert feats["centroid_hz"] == pytest.approx(10.0, abs=0.5)
    assert feats["bw_share"] < 0.01
    # strong baseline wander
    xb = x + 3.0 * np.sin(2 * np.pi * 0.2 * t)[:, None]
    fb, _, _ = DS.raw_features(xb, fs, with_rr=False)
    assert fb["bw_share"] > 0.5
    # white noise: ~0 dB high-frequency ratio; low-passed at 140 Hz: strongly negative
    wn = _noise(fs, 10, seed=2)
    fw, _, _ = DS.raw_features(wn, fs, with_rr=False)
    assert abs(fw["hf150_db"]) < 1.5
    sos = sps.butter(8, 140.0, btype="low", fs=fs, output="sos")
    fl, _, _ = DS.raw_features(sps.sosfiltfilt(sos, wn, axis=0), fs, with_rr=False)
    assert fl["hf150_db"] < -25
    # a strong 120 Hz line is a line (pl120) and does not move the harmonic-free ratio
    t10 = np.arange(int(fs * 10)) / fs
    wl = wn + 0.2 * np.sin(2 * np.pi * 120 * t10)[:, None]
    fh, _, _ = DS.raw_features(wl, fs, with_rr=False)
    assert fh["pl120_ratio_db"] > 20 and abs(fh["hf150_db"] - fw["hf150_db"]) < 1.0
    # NaN samples are counted and zeroed; flat leads counted
    xn = x.copy()
    xn[:100, 0] = np.nan
    xn[:, 3] = 0.0
    fn, _, _ = DS.raw_features(xn, fs, with_rr=False)
    assert fn["nan_share"] > 0 and fn["flat_leads"] == 1
    assert len(pm) == len(f) and f[1] - f[0] == pytest.approx(0.25)


def test_hf150_nan_below_400hz():
    feats, _, _ = DS.raw_features(_noise(300.0, 10), 300.0, with_rr=False)
    assert np.isnan(feats["hf150_db"])
    assert np.isfinite(feats["pl120_ratio_db"])


def test_rr_features_on_simulated_ecg():
    nk = pytest.importorskip("neurokit2")
    ecg = nk.ecg_simulate(duration=10, sampling_rate=400, heart_rate=72, noise=0.01, random_state=0)
    out = DS.rr_features(ecg, 400)
    assert out["hr_bpm"] == pytest.approx(72, abs=4)
    assert out["n_beats"] >= 10
    assert out["sdnn_ms"] >= 0 and out["rmssd_ms"] >= 0
    assert np.isnan(DS.rr_features(np.zeros(4000), 400)["hr_bpm"])


def test_preprocessed_features_padding():
    rng = np.random.default_rng(0)
    x = np.zeros((DS.PRE_LEN, 12))
    x[208:2041] = rng.normal(0, 1, (2041 - 208, 12))
    assert DS.valid_span(x) == (208, 2041)
    feats, f, pm = DS.preprocessed_features(x)
    assert feats["pre_pad_share"] == pytest.approx(1 - 1833 / 2250)
    assert feats["pre_valid_s"] == pytest.approx(1833 / 250)
    assert feats["pre_sd_window"] == pytest.approx(np.sqrt(1833 / 2250), rel=0.05)
    assert f[-1] == pytest.approx(125.0)
    full = rng.normal(0, 1, (DS.PRE_LEN, 12))
    ff, _, _ = DS.preprocessed_features(full)
    assert ff["pre_pad_share"] == 0.0
    empty, f0, _ = DS.preprocessed_features(np.zeros((DS.PRE_LEN, 12)))
    assert empty["pre_pad_share"] == 1.0 and np.isnan(empty["pre_centroid_hz"]) and f0.size == 0


def test_feature_matrix_log_transform():
    df = pd.DataFrame({"rms_I": [0.1, 1.0, np.nan], "centroid_hz": [5.0, 6.0, 7.0]})
    X = DS.feature_matrix(df, ["rms_I", "centroid_hz"])
    assert X.shape == (3, 2)
    assert X[0, 0] == pytest.approx(-1.0) and X[1, 0] == pytest.approx(0.0) and np.isnan(X[2, 0])
    assert X[2, 1] == 7.0


# ---------------------------------------------------------------------------
# two-sample tests and distances
# ---------------------------------------------------------------------------


def test_c2st_null_and_shift():
    rng = np.random.default_rng(0)
    n = 300
    X0 = rng.normal(0, 1, (n, 8))
    X1 = rng.normal(0, 1, (n, 8))
    y = np.r_[np.zeros(n), np.ones(n)].astype(int)
    g = np.arange(2 * n)
    s_null = DS.c2st_scores(np.vstack([X0, X1]), y, g, seed=0)
    assert np.isfinite(s_null).all()
    assert abs(M.auroc(y, s_null) - 0.5) < 0.08
    X1s = X1 + np.r_[1.0, np.zeros(7)]
    s_shift = DS.c2st_scores(np.vstack([X0, X1s]), y, g, seed=0)
    assert M.auroc(y, s_shift) > 0.7
    # an all-NaN column is dropped, NaN cells imputed
    Xn = np.vstack([X0, X1s])
    Xn = np.column_stack([Xn, np.full(2 * n, np.nan)])
    Xn[::7, 0] = np.nan
    assert M.auroc(y, DS.c2st_scores(Xn, y, g, seed=0)) > 0.65
    # gbm variant runs
    assert M.auroc(y, DS.c2st_scores(np.vstack([X0, X1s]), y, g, seed=0, model="gbm")) > 0.65


def test_c2st_rejects_repeated_patients_and_tiny_classes():
    X = np.random.default_rng(0).normal(size=(20, 3))
    y = np.r_[np.zeros(10), np.ones(10)].astype(int)
    with pytest.raises(ValueError):
        DS.c2st_scores(X, y, np.r_[np.arange(19), [0]])
    with pytest.raises(ValueError):
        DS.c2st_scores(X[:13], np.r_[np.zeros(10), np.ones(3)].astype(int), np.arange(13))


def test_task_rows_and_cap():
    df = pd.DataFrame({"sample_cell": ["PTB-XL|10s"] * 5 + ["CODE-15%|10.2s|neg"] * 7 + ["SaMi-Trop|10.2s"] * 3})
    t = DS.TASK_BY_NAME["geography_neg_long"]
    idx, y = DS.task_rows(df, t, cell_col="sample_cell")
    assert idx.size == 12 and set(y[df.iloc[idx]["sample_cell"].eq("PTB-XL|10s").to_numpy()]) == {
        0 if "PTB-XL|10s" in t.cells0 else 1}
    i2, y2 = DS.cap_per_class(idx, y, 4, np.random.default_rng(0))
    assert np.bincount(y2).tolist() == [4, 4]
    assert np.all(np.diff(i2) > 0)
    for task in DS.TASKS:
        assert not set(task.cells0) & set(task.cells1)


def test_energy_and_mmd():
    rng = np.random.default_rng(1)
    A = rng.normal(0, 1, (150, 5))
    B = rng.normal(0, 1, (150, 5))
    C = rng.normal(0.8, 1, (150, 5))
    assert DS.energy_distance(A, A) == pytest.approx(0.0, abs=1e-9)
    assert DS.energy_distance(A, C) > DS.energy_distance(A, B)
    h = DS.median_bandwidth(np.vstack([A, C]))
    assert h > 0
    assert DS.mmd_rbf(A, C, bandwidth=h) > DS.mmd_rbf(A, B, bandwidth=h)
    _, p_shift = DS.permutation_test(DS.energy_distance, A, C, n_permutations=50, seed=0)
    _, p_null = DS.permutation_test(DS.energy_distance, A, B, n_permutations=50, seed=0)
    assert p_shift <= 1 / 51 + 1e-12
    assert p_null > 0.05


def test_lead_mean_and_pca():
    cls = np.random.default_rng(0).normal(size=(30, 12, 16))
    lm = DS.lead_mean(cls)
    assert lm.shape == (30, 16) and np.allclose(lm, cls.mean(1))
    with pytest.raises(ValueError):
        DS.lead_mean(lm)
    xy, ev = DS.pca_2d(lm, fit_rows=np.arange(20))
    assert xy.shape == (30, 2) and ev.shape == (2,) and ev[0] >= ev[1]


def test_cell_prevalence_score_multi_column():
    df = pd.DataFrame({"src": ["x", "x", "y", "y"] * 2, "fmt": ["a", "b"] * 4,
                       "label": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], "outer_fold": [0] * 4 + [1] * 4})
    s = DS.cell_prevalence_score(df, ["src", "fmt"], prior_weight=0.0)
    assert s.shape == (8,) and np.isfinite(s).all()
    assert s[0] == pytest.approx(1.0) and s[4] == pytest.approx(1.0) and s[3] == pytest.approx(1.0)


def test_line_features_match_raw_features():
    fs = 400.0
    t = np.arange(int(fs * 10)) / fs
    x = _noise(fs, 10, seed=5) + 0.1 * np.sin(2 * np.pi * 120 * t)[:, None] + 0.05 * np.sin(2 * np.pi * 60 * t)[:, None]
    lf = DS.line_features(x, fs)
    rf, _, _ = DS.raw_features(x, fs, with_rr=False)
    for f0 in DS.LINES:
        k = f"pl{int(f0)}_ratio_db"
        assert lf[k] == pytest.approx(rf[k])
    assert lf["pl120_ratio_db"] > 20 and lf["pl60_ratio_db"] > 10


# ---------------------------------------------------------------------------
# the 120 Hz intervention and the sub-chain filter
# ---------------------------------------------------------------------------


def test_notch_lines_removes_the_line_and_keeps_the_rest():
    fs, n = 400.0, 4096
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    slow = np.sin(2 * np.pi * 5.0 * t)
    x = np.column_stack([slow + 0.05 * np.sin(2 * np.pi * 120.0 * t) + 1e-3 * rng.standard_normal(n)
                         for _ in range(2)])
    x[100, 1] = np.nan
    before = x.copy()
    y = DS.notch_lines(x, fs, DS.NOTCH_SETS["n120"])
    np.testing.assert_array_equal(np.isnan(x), np.isnan(before))  # input untouched
    assert np.isnan(y[100, 1]) and np.isfinite(y[:, 0]).all()  # NaN restored where it was
    f, p = DS.welch_psd(np.nan_to_num(x[:2800]), fs)
    f2, p2 = DS.welch_psd(np.nan_to_num(y[:2800]), fs)
    assert DS.line_ratio_db(f, p.mean(1), 120.0) > 30
    assert DS.line_ratio_db(f2, p2.mean(1), 120.0) < 3
    # the 5 Hz component is kept (away from the edges, which filtfilt pads)
    mid = slice(400, n - 400)
    assert np.max(np.abs(y[mid, 0] - (slow[mid] + (x[mid, 0] - slow[mid] - 0.05 * np.sin(2 * np.pi * 120 * t[mid]))))) < 0.01
    # a notch above Nyquist is skipped; an empty set is the identity
    np.testing.assert_allclose(DS.notch_lines(x[:, :1], 200.0, (120.0,)), x[:, :1])
    np.testing.assert_allclose(DS.notch_lines(x[:, :1], fs, ()), x[:, :1])
    with pytest.raises(ValueError):
        DS.notch_lines(x[:, 0], fs, (120.0,))


def test_drop_subchain_removes_flagged_records_from_both_classes():
    df = pd.DataFrame({
        "record": [f"r{i}" for i in range(8)],
        "source": ["CODE-15%"] * 4 + ["SaMi-Trop"] * 2 + ["PTB-XL", "CODE-15%"],
        "label": [0, 0, 1, 1, 1, 1, 0, 0],
        "duration_s": [10.24] * 7 + [7.3],
    })
    flags = {"r0": True, "r1": False, "r2": True, "r3": False, "r4": True, "r5": False}
    kept, counts = DS.drop_subchain(df, flags)
    assert list(kept["record"]) == ["r1", "r3", "r5", "r6", "r7"]  # PTB-XL and short records out of scope
    assert counts == {"total": 3, "CODE-15%.neg": 1, "CODE-15%.pos": 1, "SaMi-Trop.pos": 1}
    with pytest.raises(KeyError, match="r5"):
        DS.drop_subchain(df, {k: v for k, v in flags.items() if k != "r5"})


def test_feature_groups_keep_line_ratios_apart_from_line_shares():
    from scripts.experiments import dataset_shift as X

    g = X.FEATURE_GROUPS
    assert g["line_ratio"] and all(c.endswith("_ratio_db") for c in g["line_ratio"])
    assert g["line_share"] and all(c.endswith("_share_db") for c in g["line_share"])
    assert not set(g["line_ratio"]) & set(g["line_share"])
    assert g["line_ratio_120"] == ["pl120_ratio_db"]
    assert not any(c.startswith("pl") for c in g["raw_no_lines"])
    # every raw two-sample feature, plus the amplitude group's two peak-to-peak measures
    assert set(g["raw_all"]) == set(DS.RAW_C2ST_FEATURES) | {"p2p_II", "p2p_V2"}


def test_summary_probe_rows_and_retirement_gate_the_figures(tmp_path):
    from scripts.experiments import dataset_shift as X
    from scripts.experiments import register_analysis as RA
    from scripts.paper.figs import _shift_common as C
    from src.eval import registry as R

    reg = tmp_path / "registry.jsonl"
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(40), np.zeros(60)]
    sc = y + rng.normal(0, 1, y.size)

    def an(name, params, **kw):
        return RA.Analysis("shift", name, script=X.__file__, params=params, registry_path=reg, n_bootstrap=50,
                           git_sha="t", **kw)

    old = an("c2st_summary", {"v": 1})
    old.metric("c2st.task.raw", "auroc", y, sc)  # the first, single-seed corpus-statistic row
    an("cohort_profile", {"v": 1}).describe("profile.age.x", "mean", pd.Series(rng.normal(50, 10, 30)))
    new = an("c2st_summary", {"v": 2})
    for s in (0, 1, 2):
        new.metric("c2st.task.raw", "auroc", y, sc + 0.01 * s, model=X.SUMMARY_PROBE_MODEL, seed=s)
    new.metric("c2st.task.pre", "auroc", y, sc, model=X.SUMMARY_PROBE_MODEL, seed=0)  # one seed only
    rows_before = list(R.read(reg))
    assert any(k[4] == "S9.shift:c2st.task.raw" and k[0] == "dataset"
               for k in R.paper_ready(rows_before, include_analysis=True))

    X._retire_dataset_rows("c2st_summary", ("c2st.",), False, registry_path=reg, out_dir=tmp_path)
    X._retire_dataset_rows("c2st_summary", ("c2st.",), False, registry_path=reg, out_dir=tmp_path)  # idempotent
    rows_after = list(R.read(reg))
    assert len(rows_after) == len(rows_before) + 1 and rows_after[-1]["provisional"] is True
    ready = R.paper_ready(rows_after, include_analysis=True)
    assert not any(k[0] == "dataset" and k[4].startswith("S9.shift:c2st.") for k in ready)

    shift = C.ShiftRows(registry_path=reg)
    assert shift.get("c2st.task.raw", "auroc") is None  # retired corpus row: not drawn
    assert shift.seed_mean("c2st.task.pre", "auroc") is None  # one probe seed: not paper-ready
    v = shift.seed_mean("c2st.task.raw", "auroc")
    assert v is not None and v.has_ci and len({r["seed"] for r in shift.rows if r["model"] != "dataset"}) == 3
    assert shift.get("profile.age.x", "mean") is not None  # corpus statistic under the S9 exemption
    assert C.ShiftRows(registry_path=reg, paper=False).get("c2st.task.raw", "auroc") is not None
