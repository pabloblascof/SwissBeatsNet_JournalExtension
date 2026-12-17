"""S4X wave 0 (L7, N60, CCI) on CPU: the transforms, the cache builder, the P1 hook, NuRD, MMD, guards.

Everything here is synthetic and runs in seconds. The one real-data fact the
L7 window rests on -- a 7.3 s record (2934 samples at 400 Hz) becomes 1833
samples at 250 Hz and sits at [208, 2041) in the anchor's padded row -- is
restated through the anchor's own arithmetic (``_resampled_len``, the
symmetric-padding rule), not read from the cache.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.data import postproc as PP
from src.data import signals as S

SEQ, LEADS = S.SEQ_LEN, S.N_LEADS


def padded_row(length: int, seed: int = 0) -> np.ndarray:
    """A row as the anchor writes it: standardised-looking values on the valid span, exact zeros elsewhere."""
    rng = np.random.default_rng(seed)
    x = np.zeros((SEQ, LEADS), dtype=np.float32)
    s, e = PP.valid_span(length)
    x[s:e] = rng.standard_normal((e - s, LEADS)).astype(np.float32)
    return x


def zero_pattern(x: np.ndarray) -> np.ndarray:
    return np.all(x == 0, axis=1)


# --------------------------------------------------------------------------- #
# L7
# --------------------------------------------------------------------------- #


def test_seven_second_format_geometry_matches_the_anchor():
    assert S._resampled_len(2934, 400) == PP.resampled_length(2934, 400) == 1833
    assert PP.valid_span(1833) == (208, 2041) == (PP.KEEP_START, PP.KEEP_START + PP.KEEP_LEN)
    assert PP.valid_span(1835) == (207, 2042)
    assert PP.valid_span(2560) == (0, SEQ) and PP.valid_span(2250) == (0, SEQ)
    assert PP.valid_span(2000) == (125, 2125)


@pytest.mark.parametrize("short", [1833, 1835])
def test_edge_window_gives_identical_padding_for_short_and_full_records(short):
    a, b = PP.edge_window(padded_row(short, 1)), PP.edge_window(padded_row(SEQ, 2))
    np.testing.assert_array_equal(zero_pattern(a), zero_pattern(b))
    s, e = PP.KEEP_START, PP.KEEP_START + PP.KEEP_LEN
    assert zero_pattern(a)[:s].all() and zero_pattern(a)[e:].all() and not zero_pattern(a)[s:e].any()
    for length in (1834, 1900, 2000, 2249, 2500, 2560):  # every length >= 1833 lands on the same pattern
        np.testing.assert_array_equal(zero_pattern(PP.edge_window(padded_row(length, length))), zero_pattern(b))


def test_edge_window_keeps_the_window_bit_for_bit_and_leaves_the_input_alone():
    x = padded_row(1833, 3)
    x0 = x.copy()
    y = PP.edge_window(x)
    np.testing.assert_array_equal(y, x)  # the 7.3 s format is already exactly the window
    np.testing.assert_array_equal(x, x0)
    z = padded_row(2560, 4)
    yz = PP.edge_window(z)
    np.testing.assert_array_equal(yz[208:2041], z[208:2041])
    assert y.dtype == np.float32


def test_the_1835_window_would_not_equalise_the_real_short_format():
    """The window asked for originally ([207, 2042)) leaves 1-sample zero rims on 1833-sample records."""
    a = PP.edge_window(padded_row(1833, 5), keep_start=207, keep_len=1835)
    b = PP.edge_window(padded_row(SEQ, 6), keep_start=207, keep_len=1835)
    assert not np.array_equal(zero_pattern(a), zero_pattern(b))


def test_shorter_records_keep_their_wider_padding():
    x = PP.edge_window(padded_row(1575, 7))
    s, e = PP.valid_span(1575)
    assert zero_pattern(x)[:s].all() and not zero_pattern(x)[s:e].any() and zero_pattern(x)[e:].all()


# --------------------------------------------------------------------------- #
# N60
# --------------------------------------------------------------------------- #


def _tone(freq, length, phase=0.3):
    s, e = PP.valid_span(length)
    t = np.arange(SEQ) / PP.FS
    x = np.zeros((SEQ, LEADS))
    x[s:e] = np.sin(2 * np.pi * freq * t[s:e, None] + phase + 0.4 * np.arange(LEADS)[None, :])
    return x, (s, e)


def _db(y, x, span):
    s, e = span
    return 10 * np.log10(np.mean(np.asarray(y, np.float64)[s:e] ** 2) / np.mean(x[s:e] ** 2))


@pytest.mark.parametrize("length", [1833, 2250, 2560, 1000])
def test_notch60_removes_60hz_by_more_than_30db_and_keeps_10hz(length):
    x60, span = _tone(60.0, length)
    x10, _ = _tone(10.0, length)
    m = PP.valid_mask(length)
    assert _db(PP.notch60(x60, m), x60, span) < -30.0
    assert abs(_db(PP.notch60(x10, m), x10, span)) < 0.5


def test_notch60_leaves_padding_zero_and_accepts_a_per_lead_mask():
    x, (s, e) = _tone(60.0, 1833)
    x[s:e] += np.random.default_rng(0).standard_normal((e - s, LEADS))
    m = PP.valid_mask(1833)
    y = PP.notch60(x, m)
    assert y.dtype == np.float32
    assert np.all(y[:s] == 0) and np.all(y[e:] == 0)
    y2 = PP.notch60(x, np.repeat(m[:, None], LEADS, axis=1))
    np.testing.assert_allclose(y2, y, atol=1e-6)


def test_notch60_is_the_specified_filter():
    from scipy import signal as sps

    b, a = PP.notch_coefficients()
    b0, a0 = sps.iirnotch(60, 30, fs=250)
    np.testing.assert_array_equal(b, b0)
    np.testing.assert_array_equal(a, a0)
    assert PP.describe("n60")["q"] == 30.0 and PP.describe("n60")["fs"] == 250


def test_notch60_matches_plain_filtfilt_away_from_the_edges():
    """The padding only changes the edges: in the interior the result is scipy's filtfilt."""
    from scipy import signal as sps

    rng = np.random.default_rng(1)
    x = np.zeros((SEQ, LEADS))
    s, e = PP.valid_span(1833)
    x[s:e] = rng.standard_normal((e - s, LEADS))
    y = PP.notch60(x, PP.valid_mask(1833)).astype(np.float64)
    b, a = PP.notch_coefficients()
    ref = sps.filtfilt(b, a, x[s:e], axis=0)
    np.testing.assert_allclose(y[s + 400: e - 400], ref[400:-400], atol=2e-3)


# --------------------------------------------------------------------------- #
# The cache builder
# --------------------------------------------------------------------------- #


def _world(tmp_path, lengths=(1833, 2560, 2000, 1575, 1833, 2500)):
    """A 6-row base cache + metadata in the on-disk contract (n_samples at 400 Hz chosen to give ``lengths``)."""
    n = len(lengths)
    recs = [f"fake/{i}" for i in range(n)]
    n_samples = [-(-L * 8 // 5) for L in lengths]  # ceil(L * 400 / 250): int(n / 400 * 250) == L
    for L, ns in zip(lengths, n_samples):
        assert PP.resampled_length(ns, 400) == L
    meta = pd.DataFrame({"record": recs, "n_samples": n_samples, "fs": [400] * n})
    mp = tmp_path / "metadata.parquet"
    meta.to_parquet(mp)
    src = tmp_path / "sig.f32"
    mm = np.memmap(src, dtype=np.float32, mode="w+", shape=(n, SEQ, LEADS))
    for i, L in enumerate(lengths):
        mm[i] = padded_row(L, i)
    mm.flush()
    np.ones(n, np.uint8).tofile(str(src) + ".done")
    json.dump({"n": n, "shape": [n, SEQ, LEADS], "dtype": "float32", "preproc": S.PREPROC_ID,
               "records_sha256": S.records_sha256(recs), "failed_rows": [], "n_failed": 0, "complete": True},
              open(str(src) + ".json", "w"))
    return src, mp, np.array(mm), list(lengths)


@pytest.mark.parametrize("kind", PP.KINDS)
def test_builder_writes_the_transform_resumes_and_mirrors_the_sidecar(tmp_path, kind):
    src, mp, base, lengths = _world(tmp_path)
    out = tmp_path / f"sig_{kind}.f32"
    m1 = PP.build_postproc_cache(kind, src, out, mp, jobs=2, block_rows=2, limit=3)
    assert m1["n_done"] == 3 and not m1["complete"]
    m2 = PP.build_postproc_cache(kind, src, out, mp, jobs=2, block_rows=2)
    assert m2["complete"] and m2["n_done"] == len(lengths)
    got = np.memmap(out, dtype=np.float32, mode="r", shape=tuple(m2["shape"]))
    for i, L in enumerate(lengths):
        np.testing.assert_array_equal(got[i], PP.postprocess(base[i], kind, L))
    side = json.load(open(str(out) + ".json"))
    assert side["records_sha256"] == S.records_sha256([f"fake/{i}" for i in range(len(lengths))])
    assert side["preproc"] == f"{S.PREPROC_ID}+{kind}" and side["postproc"]["kind"] == kind
    assert side["n"] == len(lengths) and side["shape"] == [len(lengths), SEQ, LEADS]


def test_builder_refuses_other_kind_and_inconsistent_padding(tmp_path):
    src, mp, _base, _ = _world(tmp_path)
    out = tmp_path / "sig_x.f32"
    PP.build_postproc_cache("len7", src, out, mp, jobs=1, block_rows=2, limit=2)
    with pytest.raises(RuntimeError, match="another kind"):
        PP.build_postproc_cache("n60", src, out, mp, jobs=1, block_rows=2)
    # metadata that says a record is shorter than the padding in the cache shows is caught per row
    meta = pd.read_parquet(mp)
    meta.loc[0, "n_samples"] = 1000  # row 0 is a 1833-sample row: non-zeros where 625 samples would be padded
    bad = tmp_path / "bad.parquet"
    meta.to_parquet(bad)
    with pytest.raises(Exception, match="disagree"):
        PP.build_postproc_cache("len7", src, tmp_path / "o.f32", bad, jobs=1, block_rows=2)


# --------------------------------------------------------------------------- #
# P1 hook (scripts/experiments/p1_postproc.py)
# --------------------------------------------------------------------------- #


def test_p1_hook_applies_postproc_after_the_anchor_preprocessing_and_restores():
    from scripts.experiments import p1_postproc as W
    from src.compass import p1_runner as P1R

    calls = []

    def fake(x, fs, record, variants):
        calls.append((len(x), fs))
        return {v: padded_row(PP.resampled_length(len(x), fs), 9) for v in variants}

    f = W.make_preprocess_variants("n60", fake)
    x = np.zeros((2934, LEADS))
    out = f(x, 400, "code_15/1", ["clean", "powerline_60_s3"])
    ref = PP.notch60(padded_row(1833, 9), PP.valid_mask(1833))
    for v in out.values():
        np.testing.assert_array_equal(v, ref)
    assert calls == [(2934, 400)]
    orig = P1R.preprocess_variants
    with W.patched_preprocess("n60") as patched:
        assert P1R.preprocess_variants is patched and patched.postproc_kind == "n60"
        with pytest.raises(RuntimeError, match="already patched"):
            with W.patched_preprocess("n60"):
                pass
    assert P1R.preprocess_variants is orig
    assert W.encoder_id_for("n60") == "anchor_good_disco_n60"


# --------------------------------------------------------------------------- #
# CCI: NuRD, MMD, the fit, guards
# --------------------------------------------------------------------------- #


def _pool(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    src = rng.choice(["CODE-15%", "PTB-XL", "SaMi-Trop"], size=n, p=[0.85, 0.1, 0.05])
    dur = np.where(src == "PTB-XL", 10.0, rng.choice([7.335, 10.24], size=n, p=[0.6, 0.4]))
    p = np.where(dur < 8, 0.045, 0.007)
    y = np.where(src == "SaMi-Trop", 1, np.where(src == "PTB-XL", 0, (rng.random(n) < p).astype(int)))
    return y, src, dur


def test_nurd_weights_make_label_and_format_independent_within_code():
    from scripts.experiments import cci_head as C

    y, src, dur = _pool()
    w = C.code_format_weights(y, src, dur)
    code = src == "CODE-15%"
    fmt = C.duration_format(dur)
    assert np.all(w[~code] == 1.0)
    tab = np.array([[w[code & (y == a) & (fmt == d)].sum() for d in ("short", "long")] for a in (0, 1)])
    joint = tab / tab.sum()
    np.testing.assert_allclose(joint, np.outer(joint.sum(1), joint.sum(0)), rtol=1e-10, atol=1e-12)
    for a in (0, 1):  # each class keeps its CODE-15% total
        np.testing.assert_allclose(w[code & (y == a)].sum(), (code & (y == a)).sum(), rtol=1e-10)
    # short positives are down-weighted, long positives up-weighted (the F2 prior is removed)
    assert w[code & (y == 1) & (fmt == "short")][0] < 1 < w[code & (y == 1) & (fmt == "long")][0]
    sw = C.sampling_weights(y, w)
    np.testing.assert_allclose([sw[y == 0].sum(), sw[y == 1].sum()], [1.0, 1.0])


def test_nurd_on_source_would_delete_samitrop_which_is_why_it_is_not_used():
    from scripts.experiments import cci_head as C

    y, src, dur = _pool()
    naive = C.nurd_weights(y, C.nuisance_groups(src, dur))
    assert naive[src == "SaMi-Trop"].max() < 0.1  # p(y=1) ~ 0.05: SaMi-Trop all but removed


def test_mmd_is_near_zero_for_equal_and_positive_for_shifted_samples():
    from scripts.experiments import cci_head as C

    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(400, generator=g), torch.randn(400, generator=g)
    assert abs(float(C.mmd2_rbf(a, b))) < 0.02
    assert float(C.mmd2_rbf(a, b + 1.5)) > 0.2
    x = torch.zeros(64, requires_grad=True)
    loss = C.mmd2_rbf(x + torch.randn(64, generator=g), torch.randn(64, generator=g) + 2.0)
    loss.backward()
    assert x.grad is not None and float(x.grad.sum()) < 0  # moving a up towards b lowers the penalty


def test_class_penalty_is_the_sum_of_pairwise_mmd_with_the_shared_bandwidth():
    from scripts.experiments import cci_head as C

    g = torch.Generator().manual_seed(1)
    z = torch.randn(4, 32, generator=g, dtype=torch.float64) + torch.tensor([0.0, 0.5, 1.0, 3.0],
                                                                           dtype=torch.float64)[:, None]
    s2 = C.median_sigma2(z)
    ref = sum(C.mmd2_rbf(z[i], z[j], sigma2=s2) for i in range(4) for j in range(i + 1, 4))
    torch.testing.assert_close(C.class_mmd_penalty(z), ref, rtol=1e-10, atol=1e-12)
    assert float(C.class_mmd_penalty(z[:1])) == 0.0


def _feats(n, seed=0, d=16):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    x = rng.standard_normal((n, 12, d)).astype(np.float32) + 0.5 * y[:, None, None]
    return x, y


@pytest.mark.parametrize("demographics", [False, True])
def test_cci_fit_with_lambda0_and_unit_weights_is_exactly_the_anchor_fit(demographics):
    from scripts.experiments import cci_head as C
    from src.train.head import HeadConfig, fit_head, predict_head

    x, y = _feats(1030)
    cfg = HeadConfig(demographics=demographics)
    rng = np.random.default_rng(1)
    demo = (rng.uniform(20, 80, len(y)), rng.choice(["Male", "Female"], len(y))) if demographics else None
    h_ref, _ = fit_head(x, y, cfg, seed=3, device="cpu", demo=demo)
    h_cci, log = C.fit_cci_head(torch.from_numpy(x), np.arange(len(y)), y, cfg, seed=3, lam=0.0, demo=demo)
    for k_, v in h_ref.state_dict().items():
        torch.testing.assert_close(h_cci.state_dict()[k_], v, rtol=0, atol=0)
    p_ref = predict_head(h_ref, x, "cpu", demo=demo)
    p_cci = C.predict_rows(h_cci, torch.from_numpy(x), np.arange(len(y)), "cpu",
                           h_cci.demo_matrix(*demo) if demographics else None)
    np.testing.assert_array_equal(p_ref, p_cci)
    assert log["mmd_pairs"] == 0


def test_cci_fit_with_mmd_runs_and_reports_its_penalty():
    from scripts.experiments import cci_head as C
    from src.train.head import HeadConfig

    y, src, dur = _pool(1200, seed=2)
    x = np.random.default_rng(3).standard_normal((len(y), 12, 16)).astype(np.float32)
    x += (0.5 * y + 0.8 * (dur < 8))[:, None, None].astype(np.float32)  # a format shortcut in the features
    grp = C.nuisance_groups(src, dur)
    w = C.code_format_weights(y, src, dur)
    head, log = C.fit_cci_head(torch.from_numpy(x), np.arange(len(y)), y, HeadConfig(), seed=0, lam=1.0,
                               nurd_w=w, groups=grp, cell_batch=8, min_cell=5)
    assert log["mmd_pairs"] >= 3 and log["train_penalty"][0] != 0.0
    assert np.isfinite(log["train_loss"][0])


def _meta(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    _y, src, dur = _pool(n, seed)
    y = np.where(src == "SaMi-Trop", 1, np.where(src == "PTB-XL", 0, (rng.random(n) < 0.08).astype(int)))
    return pd.DataFrame({"record": [f"r{i}" for i in range(n)], "source": src, "duration_s": dur,
                         "label": y.astype(float), "near_normal_six": rng.choice([0.0, 1.0], n),
                         "outer_fold": rng.integers(0, 5, n), "inner_fold": rng.integers(0, 4, n),
                         "score": rng.standard_normal(n) + y})


def test_cci_rows_never_touch_the_reporting_fold():
    from scripts.experiments import cci_head as C

    meta = _meta()
    meta.loc[meta.index[:10], "label"] = np.nan  # policy-dropped rows stay out
    for k in range(5):
        for seed in range(3):
            r = C.plan_cci_rows(meta, k, seed)
            outer = meta["outer_fold"].to_numpy()
            for name in ("pool", "inner_train", "inner_val"):
                assert not np.any(outer[r[name]] == k)
                assert meta["label"].notna().to_numpy()[r[name]].all()
            assert np.all(outer[r["test"]] == k)
            assert not set(r["inner_train"]) & set(r["inner_val"])
            assert set(r["inner_train"]) | set(r["inner_val"]) == set(r["pool"])
            assert np.all(meta["inner_fold"].to_numpy()[r["inner_val"]] == seed % 4)


def test_selection_proxy_refuses_reporting_or_foreign_rows():
    from scripts.experiments import cci_head as C
    from src.run import LeakageError

    meta = _meta(8000, seed=1)
    val = meta[(meta.outer_fold != 0) & (meta.inner_fold == 1)].reset_index(drop=True)
    out = C.selection_proxy(val, seed=0, reporting_fold=0, selection_fold=1, permutations=20)
    assert np.isfinite(out[C.SELECT_NAME]["value"]) and out[C.SELECT_NAME]["n_pos"] > 0
    with pytest.raises(LeakageError):
        C.selection_proxy(meta[meta.inner_fold == 1].reset_index(drop=True), seed=0, reporting_fold=0,
                          selection_fold=1, permutations=20)
    with pytest.raises(LeakageError):
        C.selection_proxy(meta[meta.outer_fold != 0].reset_index(drop=True), seed=0, reporting_fold=0,
                          selection_fold=1, permutations=20)


def test_choose_lambda_prefers_the_best_proxy_and_the_smaller_lambda_on_ties():
    from scripts.experiments import cci_head as C

    t = lambda lam, v: {"lam": lam, "proxy": {C.SELECT_NAME: {"value": v}}}  # noqa: E731
    assert C.choose_lambda([t(0.0, 0.2), t(0.1, 0.3), t(1.0, 0.25)]) == 0.1
    assert C.choose_lambda([t(1.0, 0.3), t(0.1, 0.3)]) == 0.1
    assert C.choose_lambda([t(0.1, float("nan")), t(0.0, float("nan"))]) == 0.0


def test_wave0_configs_derive_from_the_anchor_recipe():
    import yaml

    from scripts.experiments import s4x_wave0 as W

    base = yaml.safe_load(W.BASE.read_text())
    for name in list(W.HEAD_FAMILIES) + list(W.CCI_FAMILIES):
        cfg = W.family_config(name)
        head = dict(cfg["head"])
        demo = head.pop("demographics")
        assert head == base["head"] and cfg["eval"] == base["eval"]
        assert cfg["task"] == "S4X" and cfg["run_name"] == name and cfg["split_suffix"]
        assert demo == name.endswith("_demo")
    assert W.family_config("anchor_len7")["model"] == "anchor_good_disco_len7"
    assert W.family_config("cci_len7")["objective"] == "mse_align_cci_len7"
    jobs = W.build_queue()
    ids = [j["job_id"] for j in jobs]
    assert len(ids) == len(set(ids))
    assert sum(j["job_id"].startswith("heads_") for j in jobs) == 25
    assert sum(j["job_id"].startswith("cci_") for j in jobs) == 10
