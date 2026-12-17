"""S2.3 representation probes (``src/compass/representation.py``).

Unit tests drive the statistics on small synthetic ``[n, 12, D]`` blocks
where the answer is known (collapsed leads -> cosine 1, probe at chance,
rank 1; independent leads -> cosine 0, high rank; a planted V1 signal ->
V1 beats the pooled view). The D-034 metrics are tested on blocks built as
``offset + record-common part + lead-specific part`` with the parts planted
exactly: the centred cosine must ignore the offset, the lead-specific share
must equal the planted lead-specific variance fraction, the anisotropy the
planted offset ratio, and the content probe must rank planted strata and be
blind to per-dimension scale and offset. The end-to-end tests build a tiny
world in ``tmp_path`` (metadata, splits, a 768-d feature cache) and run the
CLI against a temporary registry. Nothing under ``results/`` or ``data/`` is
touched.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.compass import representation as REP
from src.eval import registry as R
from src.run import LeakageError

D = 64


def collapsed_block(n: int, seed: int = 0, noise: float = 1e-5) -> np.ndarray:
    """Every lead of every record is (nearly) a multiple of one direction."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(D)
    u /= np.linalg.norm(u)
    scale = rng.uniform(0.5, 2.0, size=(n, 1, 1))
    return (scale * u[None, None, :] + noise * rng.standard_normal((n, 12, D))).astype(np.float32)


def independent_block(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, 12, D)).astype(np.float32)


# ---------------------------------------------------------------------------
# Cosine
# ---------------------------------------------------------------------------


def test_cosine_identical_leads_is_one():
    x = np.random.default_rng(0).standard_normal((50, D)).astype(np.float32)
    z = np.repeat(x[:, None, :], 12, axis=1)
    per_record, matrix = REP.interlead_cosine(z)
    assert per_record.shape == (50,) and matrix.shape == (12, 12)
    assert np.allclose(per_record, 1.0, atol=1e-5)
    assert np.allclose(matrix, 1.0, atol=1e-5)


def test_cosine_independent_leads_near_zero():
    per_record, matrix = REP.interlead_cosine(independent_block(400))
    assert abs(per_record.mean()) < 0.03
    assert np.allclose(np.diag(matrix), 1.0, atol=1e-5)
    off = matrix[~np.eye(12, dtype=bool)]
    assert np.abs(off).max() < 0.05
    lo, hi = REP.bootstrap_mean(per_record, n_bootstrap=200, seed=0)
    assert lo <= per_record.mean() <= hi


def test_cosine_matrix_is_symmetric_and_matches_pair_mean():
    z = independent_block(30, seed=3)
    z[:, 6:, :] += 3.0  # precordial leads share an offset -> they correlate
    per_record, matrix = REP.interlead_cosine(z)
    assert np.allclose(matrix, matrix.T)
    iu = np.triu_indices(12, k=1)
    assert np.isclose(matrix[iu].mean(), per_record.mean(), atol=1e-6)
    assert matrix[6:, 6:].mean() > matrix[:6, :6].mean()


# ---------------------------------------------------------------------------
# Effective rank
# ---------------------------------------------------------------------------


def test_effective_rank_matches_svd_definition():
    m = np.random.default_rng(1).standard_normal((300, D))
    m[:, :8] *= 10  # a few dominant directions
    mc = m - m.mean(0)
    s = np.linalg.svd(mc, compute_uv=False)
    p = s / s.sum()
    expected = float(np.exp(-(p * np.log(p)).sum()))
    assert np.isclose(REP.effective_rank(m), expected, rtol=1e-6)


def test_effective_rank_collapsed_is_about_one_and_independent_is_high():
    v, lo, hi, per_lead, _ = REP.effective_rank_records(collapsed_block(200), n_bootstrap=20, seed=0)
    assert v < 1.5 and lo < 1.5 and hi < 1.5
    assert all(r < 1.5 for r in per_lead)
    v2, lo2, hi2, per_lead2, info = REP.effective_rank_records(independent_block(200), n_bootstrap=20, seed=0)
    assert v2 > 0.8 * D and 0.7 * D < lo2 <= v2 <= hi2  # recentred interval brackets the point
    assert info["percentile"][1] < v2 and info["bias"] < 0  # ... whereas the raw percentile sits below it
    assert all(r > 0.7 * D for r in per_lead2)


def test_effective_rank_interval_is_percentile_recentred_by_bias_and_no_bootstrap_gives_nan():
    z = independent_block(60, seed=9)
    v, lo, hi, _, info = REP.effective_rank_records(z, n_bootstrap=30, seed=1)
    # reproduce the replicates independently of the weighted-Gram shortcut
    rng = np.random.default_rng(1)
    reps = np.array([REP.effective_rank(z[rng.integers(0, 60, size=60)].reshape(-1, D)) for _ in range(30)])
    q_lo, q_hi = np.percentile(reps, [2.5, 97.5])
    bias = reps.mean() - v
    assert np.isclose(info["bias"], bias, atol=1e-3)
    assert np.allclose(info["percentile"], [q_lo, q_hi], atol=1e-3)
    assert np.isclose(lo, q_lo - bias, atol=1e-3) and np.isclose(hi, q_hi - bias, atol=1e-3)
    assert np.isclose(hi - lo, q_hi - q_lo, atol=1e-3)  # width preserved
    assert q_hi < v <= hi and lo <= v  # raw interval below the point; recentred one brackets it
    v0, lo0, hi0, _, info0 = REP.effective_rank_records(z, n_bootstrap=0, seed=1)
    assert v0 == v and np.isnan(lo0) and np.isnan(hi0) and info0 == {}


def test_bootstrap_mean_zero_replicates_is_nan():
    lo, hi = REP.bootstrap_mean(np.arange(10.0), n_bootstrap=0, seed=0)
    assert np.isnan(lo) and np.isnan(hi)


def test_effective_rank_weighted_gram_equals_direct_svd():
    z = independent_block(40, seed=5)
    z[:, :, :4] *= 5
    v, _, _, per_lead, _ = REP.effective_rank_records(z, n_bootstrap=0, seed=0)
    assert np.isclose(v, REP.effective_rank(z.reshape(-1, D)), rtol=1e-5)
    assert np.isclose(per_lead[REP.V1], REP.effective_rank(z[:, REP.V1, :]), rtol=1e-6)


# ---------------------------------------------------------------------------
# Lead-identity probe
# ---------------------------------------------------------------------------


def test_lead_probe_at_chance_when_leads_identical():
    x = np.random.default_rng(0).standard_normal((120, D)).astype(np.float32)
    z = np.repeat(x[:, None, :], 12, axis=1)
    res = REP.lead_identity_probe(z[:80], z[80:], seed=0, n_bootstrap=50)
    assert res.metric == "accuracy"
    assert abs(res.value - REP.CHANCE_LEAD_PROBE) < 0.02
    assert res.ci_low <= res.value <= res.ci_high
    assert "lead-agnostic" in res.notes and "chance=" in res.notes
    assert f"converged={res.extra['converged']} n_iter={res.extra['n_iter']}" in res.notes
    assert res.extra["converged"] == (res.extra["n_iter"] < REP.MAX_ITER)


def test_lead_probe_near_chance_when_leads_independent():
    z = independent_block(300, seed=2)
    res = REP.lead_identity_probe(z[:200], z[200:], seed=0, n_bootstrap=50)
    assert res.value < 0.2


def test_lead_probe_perfect_when_leads_carry_identity():
    z = independent_block(150, seed=4)
    offsets = np.zeros((12, D), dtype=np.float32)
    offsets[np.arange(12), np.arange(12)] = 4.0  # lead l gets +4 on dim l
    z = z + offsets[None]
    res = REP.lead_identity_probe(z[:100], z[100:], seed=0, n_bootstrap=50)
    assert res.value > 0.95
    assert res.n_total == 50 * 12
    assert set(res.extra["per_lead_recall"]) == set(REP.LEAD_NAMES)


# ---------------------------------------------------------------------------
# RBBB decodability
# ---------------------------------------------------------------------------


def test_rbbb_v1_beats_pooled_when_signal_planted_in_v1():
    rng = np.random.default_rng(7)
    n = 600
    z = independent_block(n, seed=8)
    y = (rng.random(n) < 0.15).astype(int)
    z[y == 1, REP.V1, :6] += 2.5
    tr, te = np.arange(400), np.arange(400, n)
    v1 = REP.rbbb_decodability(z[tr, REP.V1, :], y[tr], z[te, REP.V1, :], y[te], view="v1", seed=0, n_bootstrap=50)
    pooled = REP.rbbb_decodability(z[tr].mean(1), y[tr], z[te].mean(1), y[te], view="leadmean", seed=0,
                                   n_bootstrap=50)
    assert v1.metric == pooled.metric == "auroc"
    assert v1.value > pooled.value
    assert v1.value > 0.9
    assert v1.ci_low <= v1.value <= v1.ci_high
    assert v1.n_pos == int(y[te].sum()) and v1.n_total == len(te)
    assert "view=v1" in v1.notes and "view=leadmean" in pooled.notes
    assert "converged=" in v1.notes and "n_iter=" in v1.notes and "converged" in v1.extra


def test_rbbb_single_class_returns_none():
    z = independent_block(40)
    assert REP.rbbb_decodability(z[:20, 6], np.zeros(20), z[20:, 6], np.ones(20), view="v1") is None


# ---------------------------------------------------------------------------
# D-034: centred geometry on a planted offset
# ---------------------------------------------------------------------------


def planted_block(n: int = 400, *, offset: float = 25.0, sigma_common: float = 1.0, sigma_lead: float = 0.6,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray, float, float]:
    """``z = o + c_b + e_bl`` with the record-common part ``c`` centred over
    records and the lead-specific part ``e`` centred over each record's leads,
    so the pooled mean is exactly ``o`` and the cross term vanishes: the
    lead-specific share of the centred variance is exactly
    ``sum ||e||^2 / (12 sum ||c||^2 + sum ||e||^2)``.

    Returns ``(z [n, 12, D] float32, o [D], planted_share, planted_mean_sq)``
    with ``planted_mean_sq = E||z - o||^2`` over records and leads."""
    rng = np.random.default_rng(seed)
    c = sigma_common * rng.standard_normal((n, 1, D))
    c -= c.mean(axis=0, keepdims=True)
    e = sigma_lead * rng.standard_normal((n, 12, D))
    e -= e.mean(axis=1, keepdims=True)
    u = rng.standard_normal(D)
    o = offset * u / np.linalg.norm(u)
    z = (o + c + e).astype(np.float32)
    ss_c, ss_e = 12.0 * float((c ** 2).sum()), float((e ** 2).sum())
    return z, o, ss_e / (ss_c + ss_e), (ss_c + ss_e) / (n * 12)


def test_pooled_mean_is_the_record_by_lead_mean():
    z, o, _, _ = planted_block(n=120, seed=1)
    mu = REP.pooled_mean(z)
    assert mu.shape == (D,) and mu.dtype == np.float64
    assert np.allclose(mu, z.astype(np.float64).reshape(-1, D).mean(0))
    assert np.allclose(mu, o, atol=1e-4)  # the planted parts are centred exactly
    with pytest.raises(ValueError):
        REP.pooled_mean(np.zeros((0, 12, D), dtype=np.float32))


def test_centred_cosine_ignores_a_shared_offset():
    z0, o, _, _ = planted_block(offset=0.0, seed=2)
    per0, mat0 = REP.centred_interlead_cosine(z0, REP.pooled_mean(z0))
    for offset in (25.0, 200.0):
        z, _, _, _ = planted_block(offset=offset, seed=2)
        per, mat = REP.centred_interlead_cosine(z, REP.pooled_mean(z))
        assert np.allclose(per, per0, atol=2e-4) and np.allclose(mat, mat0, atol=2e-4)
        # ... while the uncentred cosine is carried by the offset
        raw, _ = REP.interlead_cosine(z)
        assert raw.mean() > 0.9 > per.mean() + 0.1
    # the default (center=None) is the uncentred cosine, bit for bit
    assert np.array_equal(REP.interlead_cosine(z0)[0], REP.interlead_cosine(z0, center=None)[0])
    # centred on the pooled mean, the cosine is set by the planted parts (isotropic c, and e
    # centred over leads so Cov(e_i, e_j) = -s_e^2/12): (s_c^2 - s_e^2/12) / (s_c^2 + s_e^2 * 11/12)
    expected = (1.0 - 0.36 / 12) / (1.0 + 0.36 * 11 / 12)
    assert abs(per0.mean() - expected) < 0.03


def test_lead_specific_share_equals_the_planted_fraction():
    for offset, sc, se in ((0.0, 1.0, 0.6), (25.0, 1.0, 0.6), (300.0, 0.3, 1.5)):
        z, o, planted, _ = planted_block(offset=offset, sigma_common=sc, sigma_lead=se, seed=3)
        share = REP.lead_specific_share(z, REP.pooled_mean(z))
        assert np.isclose(share, planted, rtol=2e-4), (offset, share, planted)
        # centring on the true offset gives the same number; an uncentred "share" would not
        assert np.isclose(REP.lead_specific_share(z, o), planted, rtol=2e-4)
        if offset > 0:
            assert REP.lead_specific_share(z, np.zeros(D)) < 0.5 * planted
    # limits: identical leads -> 0; no record-common part -> 1
    x = np.random.default_rng(0).standard_normal((50, D)).astype(np.float32)
    assert REP.lead_specific_share(np.repeat(x[:, None], 12, axis=1), np.zeros(D)) == pytest.approx(0.0, abs=1e-12)
    z, _, planted, _ = planted_block(sigma_common=0.0, seed=4)
    assert planted == 1.0 and REP.lead_specific_share(z, REP.pooled_mean(z)) == pytest.approx(1.0, abs=1e-6)


def test_lead_variance_terms_per_record():
    z, o, _, _ = planted_block(n=30, seed=5)
    within, total = REP.lead_variance_terms(z, o)
    zz = z.astype(np.float64)
    assert np.allclose(within, ((zz - zz.mean(1, keepdims=True)) ** 2).sum(axis=(1, 2)))
    assert np.allclose(total, ((zz - o) ** 2).sum(axis=(1, 2)))
    with pytest.raises(ValueError):
        REP.lead_variance_terms(z, np.zeros(D + 1))


def test_anisotropy_is_the_planted_offset_ratio():
    for offset in (0.0, 5.0, 60.0):
        z, o, _, mean_sq = planted_block(offset=offset, seed=6)
        mu = REP.pooled_mean(z)
        value = REP.anisotropy(z, mu)
        assert np.isclose(value, offset ** 2 / mean_sq, rtol=1e-3, atol=1e-6)
        # the definition, directly
        dev = z.astype(np.float64) - mu
        assert np.isclose(value, float(mu @ mu) / float((dev ** 2).sum(-1).mean()), rtol=1e-9)


def test_bootstrap_ratio_brackets_the_point_and_handles_zero_replicates():
    rng = np.random.default_rng(0)
    num, den = rng.random(300), 1.0 + rng.random(300)
    lo, hi = REP.bootstrap_ratio(num, den, n_bootstrap=200, seed=0)
    assert lo < num.sum() / den.sum() < hi and hi - lo < 0.1
    assert all(np.isnan(v) for v in REP.bootstrap_ratio(num, den, n_bootstrap=0, seed=0))
    with pytest.raises(ValueError):
        REP.bootstrap_ratio(num, den[:10], n_bootstrap=5, seed=0)


def test_compute_centred_registers_three_rows_per_kind():
    z, _, _, _ = planted_block(n=500, seed=7)
    z_pool, z_test = z[:300], z[300:]
    out = REP.compute_centred("cls", z_pool, z_test, seed=0, n_bootstrap=50, verbose=False)
    assert set(out.results) == {"S23_interlead_cosine_centred_cls", "S23_lead_specific_share_cls",
                                "S23_anisotropy_cls"}
    metrics = {k: r.metric for k, r in out.results.items()}
    assert metrics == {"S23_interlead_cosine_centred_cls": "cosine", "S23_lead_specific_share_cls": "share",
                       "S23_anisotropy_cls": "ratio"}
    for r in out.results.values():
        assert r.ci_low <= r.value <= r.ci_high and "n_pool=300" in r.notes and "D-034" in r.notes
    assert np.asarray(out.extras["interlead_cosine_centred"]["matrix"]).shape == (12, 12)
    assert out.extras["centre"]["n_pool"] == 300


def test_compute_centred_uses_the_pool_mean_not_the_test_mean():
    z, o, planted, _ = planted_block(n=300, offset=25.0, seed=9)
    shifted_pool = z + np.float32(3.0)  # a pool whose mean is off by a constant vector
    a = REP.compute_centred("cls", z, z, seed=0, n_bootstrap=5, verbose=False)
    b = REP.compute_centred("cls", shifted_pool, z, seed=0, n_bootstrap=5, verbose=False)
    share_a = a.results["S23_lead_specific_share_cls"].value
    share_b = b.results["S23_lead_specific_share_cls"].value
    assert share_a == pytest.approx(planted, rel=2e-4)
    assert share_b < share_a  # the misplaced centre adds shared variance to the denominator
    assert (b.results["S23_anisotropy_cls"].value != a.results["S23_anisotropy_cls"].value)


# ---------------------------------------------------------------------------
# D-034: linear content probe
# ---------------------------------------------------------------------------


def content_world(n: int, seed: int, strong: float = 0.9, weak: float = 0.15):
    """Positives (20%) split into 'abnormal' (strong shift on dims 0-3 in every
    lead) and 'near-normal' (a weak shift in the same direction); negatives
    unshifted."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 12, D)).astype(np.float32)
    y = (rng.random(n) < 0.2).astype(int)
    abnormal = (y == 1) & (rng.random(n) < 0.4)
    near = (y == 1) & ~abnormal
    z[abnormal, :, :4] += strong
    z[near, :, :4] += weak
    return z, y, near, abnormal


def test_content_probe_ranks_the_planted_strata():
    z_tr, y_tr, _, _ = content_world(3000, seed=1)
    z_te, y_te, near, abn = content_world(3000, seed=2)
    strata = {"all": y_te == 1, "near_normal": near, "abnormal": abn}
    res, info = REP.content_probe(z_tr, y_tr, z_te, y_te, strata, seed=0, n_bootstrap=100)
    assert set(res) == {"all", "near_normal", "abnormal"}
    assert res["abnormal"].value > res["all"].value > res["near_normal"].value > 0.6
    for name, r in res.items():
        assert r.metric == "auroc" and r.ci_low <= r.value <= r.ci_high
        assert r.n_pos == int(strata[name].sum()) and r.n_total == int((y_te == 0).sum()) + r.n_pos
        assert f"stratum={name}" in r.notes and "converged=" in r.notes and "C=0.05" in r.notes
    assert info["converged"] and set(info["n_iter_per_lead"]) == set(REP.LEAD_NAMES)
    assert info["n_train"] == 3000 and info["n_train_pos"] == int(y_tr.sum())
    # the point is src.eval.metrics.auroc on the stratum frame
    scores, _ = REP.content_probe_scores(z_tr, y_tr, z_te, seed=0)
    sel = (y_te == 0) | near
    from src.eval import metrics as M
    assert res["near_normal"].value == pytest.approx(M.auroc(y_te[sel], scores[sel]))


def test_content_probe_is_blind_to_per_dimension_scale_and_offset():
    """Linear content is a property of the information, not the geometry: a
    per-dimension affine map (spread ~10^4, large offset) leaves it unchanged."""
    z_tr, y_tr, _, _ = content_world(1500, seed=3)
    z_te, y_te, near, abn = content_world(1500, seed=4)
    strata = {"all": y_te == 1, "near_normal": near, "abnormal": abn}
    rng = np.random.default_rng(5)
    scale = (10.0 ** rng.uniform(-1.5, 1.5, size=D)).astype(np.float32)
    shift = (20.0 * rng.standard_normal(D)).astype(np.float32)
    a, _ = REP.content_probe(z_tr, y_tr, z_te, y_te, strata, seed=0, n_bootstrap=5)
    b, _ = REP.content_probe(z_tr * scale + shift, y_tr, z_te * scale + shift, y_te, strata, seed=0, n_bootstrap=5)
    for name in strata:
        assert abs(a[name].value - b[name].value) < 2e-3, name


def test_content_probe_skips_an_empty_stratum_and_refuses_one_class():
    z_tr, y_tr, _, _ = content_world(600, seed=6)
    z_te, y_te, near, _ = content_world(600, seed=7)
    res, info = REP.content_probe(z_tr, y_tr, z_te, y_te, {"all": y_te == 1, "abnormal": np.zeros(600, bool)},
                                  seed=0, n_bootstrap=5)
    assert set(res) == {"all"} and info["strata"]["abnormal"]["n_pos"] == 0
    with pytest.raises(ValueError, match="both classes"):
        REP.content_probe_scores(z_tr, np.zeros(600, int), z_te)
    with pytest.raises(ValueError, match="mask shape"):
        REP.content_probe(z_tr, y_tr, z_te, y_te, {"all": np.ones(5, bool)}, n_bootstrap=5)


def test_content_strata_follow_the_p2_partition():
    meta = make_meta(300, seed=2)
    meta["near_normal_six"] = np.where(meta["source"] == "CODE-15%", 1.0 - meta["RBBB"], np.nan)
    rows = np.arange(300)
    y, strata = REP.content_strata(meta, rows)
    from src.compass import p2_near_normal
    part = p2_near_normal.partition(meta, "six")
    assert np.array_equal(strata["all"], y == 1)
    assert np.array_equal(strata["near_normal"], part.near_normal_pos)
    assert np.array_equal(strata["abnormal"], part.abnormal_pos)
    samitrop = meta["source"].to_numpy() == "SaMi-Trop"
    assert strata["all"][samitrop].all()  # SaMi-Trop positives enter only the overall set
    assert not (strata["near_normal"] | strata["abnormal"])[samitrop].any()
    meta.loc[5, "label"] = np.nan
    with pytest.raises(ValueError, match="labelled"):
        REP.content_strata(meta, rows)


def test_pretrain_diagnostics_agree_with_the_compass_definitions():
    """``src.objectives.pretrain.centred_geometry`` (torch, the batch as its own
    centre) and this module's numpy statistics are one definition."""
    import torch

    from src.objectives import pretrain as P

    for offset in (0.0, 40.0):
        z, _, planted, _ = planted_block(n=64, offset=offset, seed=10)
        mu = REP.pooled_mean(z)
        g = P.centred_geometry(torch.from_numpy(z))
        assert g["cos"] == pytest.approx(REP.centred_interlead_cosine(z, mu)[0].mean(), abs=1e-5)
        assert g["share"] == pytest.approx(REP.lead_specific_share(z, mu), rel=1e-6)
        assert g["share"] == pytest.approx(planted, rel=2e-4)
        assert g["anisotropy"] == pytest.approx(REP.anisotropy(z, mu), rel=1e-6, abs=1e-9)


def test_limit_threads_never_raises_the_blas_pools():
    """Raising OpenBLAS above its load-time pool segfaults sklearn's lbfgs
    (seen with OPENBLAS_NUM_THREADS=4 and a limit of 8), so limit_threads
    may lower the pools but never raise them."""
    from threadpoolctl import threadpool_info, threadpool_limits

    with threadpool_limits(limits=2):
        REP.limit_threads(8)
        after = {i["user_api"]: i["num_threads"] for i in threadpool_info() if i["user_api"] in ("blas", "openmp")}
        assert after and all(v <= 2 for v in after.values()), after
    with threadpool_limits(limits=6):
        REP.limit_threads(3)
        after = [i["num_threads"] for i in threadpool_info() if i["user_api"] in ("blas", "openmp")]
        assert after and all(v <= 3 for v in after)


# ---------------------------------------------------------------------------
# Reading rows
# ---------------------------------------------------------------------------


def test_read_rows_parallel_pread_matches_memmap_indexing(tmp_path):
    x = np.random.default_rng(0).standard_normal((500, 12, 16)).astype(np.float32)
    path = tmp_path / "f.f32"
    w = np.memmap(path, dtype=np.float32, mode="w+", shape=x.shape)
    w[:] = x
    w.flush()
    mm = np.memmap(path, dtype=np.float32, mode="r", shape=x.shape)
    rows = np.array([5, 3, 4, 499, 0, 3, 250, 251, 252, 253, 10])  # unsorted, a duplicate, a run
    assert REP._whole_file_memmap(mm) and not REP._whole_file_memmap(mm[10:])
    assert np.array_equal(REP.read_rows(mm, rows), x[rows])
    assert np.array_equal(REP.read_rows(mm, rows, threads=8), x[rows])
    # long consecutive runs are cut into several reads
    run = np.arange(20, 420)
    assert np.array_equal(REP._pread_rows(mm, run, 4, max_read_bytes=12 * 16 * 4 * 7), x[run])
    # a view is not a whole file: falls back to indexing, still correct
    sub = rows[rows < 490]
    assert np.array_equal(REP.read_rows(mm[10:], sub, threads=8), x[10:][sub])
    with pytest.raises(IndexError):
        REP.read_rows(mm, np.array([1, 500]), threads=4)


# ---------------------------------------------------------------------------
# Rows and the leakage guard
# ---------------------------------------------------------------------------


def make_meta(n: int, n_outer: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.7, 0.1, 0.2])
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0, (rng.random(n) < 0.2).astype(int)))
    rbbb = np.where(source == "CODE-15%", (rng.random(n) < 0.2).astype(float), np.nan)
    rbbb[np.flatnonzero(source == "CODE-15%")[:3]] = np.nan  # a few CODE rows without the label
    return pd.DataFrame({
        "record": [f"r{i}" for i in range(n)], "source": source,
        "patient_key": [f"p{i}" for i in range(n)],
        "outer_fold": rng.integers(0, n_outer, size=n), "inner_fold": rng.integers(0, 4, size=n),
        "label": label.astype(float), "RBBB": rbbb,
    })


def test_select_rows_never_returns_fold_k_in_pool():
    meta = make_meta(500)
    meta.loc[[0, 1, 2], "outer_fold"] = -1
    meta.loc[[3, 4], "label"] = np.nan
    valid = np.ones(len(meta), dtype=bool)
    valid[[5, 6]] = False
    for k in range(4):
        plan = REP.select_rows(meta, k, valid, subsample=100, lead_probe_records=30, seed=k)
        outer = meta["outer_fold"].to_numpy()
        assert not (outer[plan.pool] == k).any()
        assert (outer[plan.test] == k).all()
        assert (outer[plan.pool] >= 0).all()
        assert np.intersect1d(plan.pool, plan.test).size == 0
        assert set(plan.lead_probe_train) <= set(plan.pool)
        assert len(plan.pool) == 100 and len(plan.test) <= 100
        assert not np.isin([3, 4, 5, 6], np.concatenate([plan.pool, plan.test])).any()
        assert meta["label"].iloc[plan.pool].notna().all()
    # seeded: same seed, same rows
    a = REP.select_rows(meta, 1, valid, subsample=50, lead_probe_records=10, seed=3)
    b = REP.select_rows(meta, 1, valid, subsample=50, lead_probe_records=10, seed=3)
    assert np.array_equal(a.pool, b.pool) and np.array_equal(a.test, b.test)


def test_check_disjoint_trips_on_fold_k_and_on_overlap():
    outer = np.array([0, 1, 2, 3, 1, 2])
    REP.check_disjoint(np.array([0, 2, 3]), np.array([1, 4]), outer, k=1)
    with pytest.raises(LeakageError):
        REP.check_disjoint(np.array([0, 1, 2]), np.array([4]), outer, k=1)
    with pytest.raises(LeakageError):
        REP.check_disjoint(np.array([0, 2]), np.array([2, 5]), outer, k=1)


def test_select_content_rows_adds_every_positive_and_stays_disjoint():
    meta = make_meta(600, seed=4)
    meta.loc[[0, 1], "outer_fold"] = -1
    meta.loc[[2, 3], "label"] = np.nan
    valid = np.ones(len(meta), dtype=bool)
    valid[[4, 5, 6]] = False
    outer = meta["outer_fold"].to_numpy()
    label = meta["label"].to_numpy()
    for k in range(4):
        plan = REP.select_rows(meta, k, valid, subsample=60, lead_probe_records=10, seed=k)
        cr = REP.select_content_rows(meta, k, valid, plan)
        pos = (label == 1) & valid
        pool_pos = set(np.flatnonzero(pos & (outer != k) & (outer >= 0)))
        test_pos = set(np.flatnonzero(pos & (outer == k)))
        assert set(cr.train) == set(plan.pool) | pool_pos and set(cr.test) == set(plan.test) | test_pos
        assert np.all(np.diff(cr.train) > 0) and np.all(np.diff(cr.test) > 0)
        assert not (outer[cr.train] == k).any() and (outer[cr.train] >= 0).all() and (outer[cr.test] == k).all()
        assert np.intersect1d(cr.train, cr.test).size == 0
        assert not np.isin([0, 1, 2, 3, 4, 5, 6], np.concatenate([cr.train, cr.test])).any()
        c = cr.counts(meta)
        assert c["n_content_train_pos"] == len(pool_pos) and c["n_content_test_pos"] == len(test_pos)


def test_rbbb_labels_only_code_with_label():
    meta = make_meta(200)
    rows = np.arange(200)
    pos, y = REP.rbbb_labels(meta, rows)
    assert (meta["source"].to_numpy()[pos] == "CODE-15%").all()
    assert not np.isnan(meta["RBBB"].to_numpy()[pos]).any()
    assert set(np.unique(y)) <= {0, 1}


# ---------------------------------------------------------------------------
# End to end on a synthetic feature cache
# ---------------------------------------------------------------------------

N_WORLD, N_OUTER = 600, 3


def make_world(tmp_path):
    rng = np.random.default_rng(11)
    n = N_WORLD
    source = rng.choice(["CODE-15%", "SaMi-Trop", "PTB-XL"], size=n, p=[0.7, 0.1, 0.2])
    label = np.where(source == "SaMi-Trop", 1, np.where(source == "PTB-XL", 0, (rng.random(n) < 0.2).astype(int)))
    rbbb = np.where(source == "CODE-15%", (rng.random(n) < 0.2).astype(float), np.nan)
    record = [f"code_15/{i}" if s == "CODE-15%" else f"samitrop/{i}" if s == "SaMi-Trop"
              else f"ptbxl/00000/{i:05d}_hr" for i, s in enumerate(source)]
    patient = [f"code15:{i}" if s == "CODE-15%" else f"samitrop:{i}" if s == "SaMi-Trop" else f"ptbxl:{i}"
               for i, s in enumerate(source)]
    fs = np.where(source == "PTB-XL", 500, 400)
    dur = np.where(source == "PTB-XL", 10.0, 7.3)
    meta = pd.DataFrame({
        "record": record, "source": source, "exam_id": np.arange(n), "patient_key": patient,
        "age": rng.uniform(20, 80, n), "sex": rng.choice(["Male", "Female"], n),
        "chagas_raw": label, "ever_positive": label,
        "label_any_positive": label.astype(float), "label_majority_pos": label.astype(float),
        "label_majority_neg": label.astype(float), "label_drop_conflicting": label.astype(float),
        "label_exam_level": label.astype(float),
        "1dAVb": 0.0, "RBBB": rbbb, "LBBB": 0.0, "SB": 0.0, "ST": 0.0, "AF": 0.0,
        "normal_ecg": 0.0, "n_abnormal": rbbb, "near_normal_six": 1.0 - rbbb, "label_provenance": "synthetic",
        "fs": fs, "n_samples": (fs * dur).astype(int), "duration_s": dur,
        "age_band": rng.choice(["<40", "40-60", ">60"], n), "outer_fold": -1, "inner_fold": -1,
    })
    from src.data.metadata import COLUMNS
    assert list(meta.columns) == COLUMNS
    meta.loc[7, "label_any_positive"] = np.nan  # dropped under the policy
    splits = {"version": 1, "seed": 1, "n_outer": N_OUTER, "n_inner": 4, "stratify": ["source"],
              "sha256_of_patient_table": "x", "outer": {p: i % N_OUTER for i, p in enumerate(patient)},
              "inner": {p: i % 4 for i, p in enumerate(patient)}}
    cache = tmp_path / "cache"
    fdir = cache / "features" / "anchor_good_disco"
    fdir.mkdir(parents=True)
    meta.to_parquet(cache / "metadata.parquet", index=False)
    (tmp_path / "splits.json").write_text(json.dumps(splits))
    x = rng.standard_normal((n, 12, 768)).astype(np.float32)
    x[np.nan_to_num(rbbb) == 1, REP.V1, :8] += 2.5  # RBBB lives in V1
    x += np.eye(12, 768, dtype=np.float32)[None] * 8.0  # a lead-identity direction
    x[9] = 0.0  # a failed row
    for kind in ("cls", "mean"):
        mm = np.memmap(fdir / f"{kind}.f32", dtype=np.float32, mode="w+", shape=x.shape)
        mm[:] = x if kind == "cls" else x * 0.5 + 0.1
        mm.flush()
    (fdir / "meta.json").write_text(json.dumps({"n": n, "encoder_id": "anchor_good_disco", "sha256": "0" * 64,
                                                "preproc": "anchor_v1", "failed_rows": [9]}))
    return meta


def test_end_to_end_registers_rows(tmp_path):
    make_world(tmp_path)
    registry = tmp_path / "registry.jsonl"
    out_dir = tmp_path / "runs" / "repr_anchor_good_disco_f1_s0"
    argv = ["--encoder-id", "anchor_good_disco", "--outer-fold", "1", "--seed", "0", "--subsample", "150",
            "--lead-probe-records", "120", "--n-bootstrap", "20",
            "--metadata", str(tmp_path / "cache" / "metadata.parquet"), "--splits", str(tmp_path / "splits.json"),
            "--features-root", str(tmp_path / "cache" / "features"), "--registry-path", str(registry),
            "--out-dir", str(out_dir), "--provisional", "--quiet"]
    assert REP.main(argv) == 0

    rows = list(R.read(registry))  # validates every row against the schema
    eval_sets = {r["eval_set"] for r in rows}
    original = {"S23_interlead_cosine_mean", "S23_interlead_cosine_cls", "S23_effective_rank_mean",
                "S23_effective_rank_cls", "S23_lead_identity_probe_mean", "S23_lead_identity_probe_cls",
                "S23_rbbb_decodability_v1_cls", "S23_rbbb_decodability_leadmean_cls",
                "S23_rbbb_decodability_v1_mean", "S23_rbbb_decodability_leadmean_mean"}
    expected = original | set(REP.new_eval_sets())
    assert len(expected) == 10 + 12
    assert eval_sets == expected
    assert len(rows) == len(expected)
    by_set = {r["eval_set"]: r for r in rows}
    assert by_set["S23_interlead_cosine_cls"]["metric"] == "cosine"
    assert by_set["S23_effective_rank_cls"]["metric"] == "rank"
    assert by_set["S23_lead_identity_probe_cls"]["metric"] == "accuracy"
    assert by_set["S23_rbbb_decodability_v1_cls"]["metric"] == "auroc"
    assert by_set["S23_interlead_cosine_centred_cls"]["metric"] == "cosine"
    assert by_set["S23_lead_specific_share_cls"]["metric"] == "share"
    assert by_set["S23_anisotropy_cls"]["metric"] == "ratio"
    for s in ("", "near_normal_", "abnormal_"):
        assert by_set[f"S23_content_probe_{s}cls"]["metric"] == "auroc"
    assert "UNCENTRED" in by_set["S23_interlead_cosine_cls"]["notes"]
    # The 'mean' cache is 0.5 * cls + 0.1: the centred geometry is identical, the offset is not.
    for probe in ("interlead_cosine_centred", "lead_specific_share"):
        assert by_set[f"S23_{probe}_mean"]["value"] == pytest.approx(by_set[f"S23_{probe}_cls"]["value"], abs=1e-4)
    assert by_set["S23_anisotropy_mean"]["value"] > by_set["S23_anisotropy_cls"]["value"]
    assert by_set["S23_content_probe_mean"]["value"] == pytest.approx(by_set["S23_content_probe_cls"]["value"],
                                                                      abs=1e-2)
    # content-probe strata: positives of the stratum vs every negative of the scored rows
    n_neg = {by_set[f"S23_content_probe_{s}cls"]["n_total"] - by_set[f"S23_content_probe_{s}cls"]["n_pos"]
             for s in ("", "near_normal_", "abnormal_")}
    assert len(n_neg) == 1
    assert (by_set["S23_content_probe_near_normal_cls"]["n_pos"] + by_set["S23_content_probe_abnormal_cls"]["n_pos"]
            <= by_set["S23_content_probe_cls"]["n_pos"])
    for r in rows:
        assert r["model"] == "anchor_good_disco" and r["objective"] == "mse_align" and r["beta"] == 1.0
        assert r["split"] == "outer_fold_1" and r["seed"] == 0 and r["provisional"] is True
        assert "task=S2.3" in r["notes"] and "policy=any_positive" in r["notes"]
        assert r["ci_low"] <= r["value"] <= r["ci_high"]
        assert r["run_id"] == "repr_anchor_good_disco_f1_s0"
        assert r["config_sha"] == rows[0]["config_sha"] and len(r["config_sha"]) == 64
    # the planted structure is recovered
    assert by_set["S23_lead_identity_probe_cls"]["value"] > 0.9
    assert by_set["S23_rbbb_decodability_v1_cls"]["value"] > by_set["S23_rbbb_decodability_leadmean_cls"]["value"]
    assert by_set["S23_rbbb_decodability_v1_cls"]["n_pos"] > 0
    # cosine of the shifted 'mean' cache is higher than the centred 'cls' one
    assert by_set["S23_interlead_cosine_mean"]["value"] > by_set["S23_interlead_cosine_cls"]["value"]

    # run-dir artefacts
    rep = json.loads((out_dir / "representation.json").read_text())
    mat = np.asarray(rep["kinds"]["cls"]["interlead_cosine"]["matrix"])
    assert mat.shape == (12, 12) and np.allclose(np.diag(mat), 1.0, atol=1e-4)
    assert rep["kinds"]["cls"]["interlead_cosine"]["lead_names"] == list(REP.LEAD_NAMES)
    assert set(rep["kinds"]["cls"]["effective_rank"]["per_lead"]) == set(REP.LEAD_NAMES)
    assert "bias" in rep["kinds"]["cls"]["effective_rank"] and "percentile" in rep["kinds"]["cls"]["effective_rank"]
    rk = by_set["S23_effective_rank_cls"]
    assert rk["ci_low"] <= rk["value"] <= rk["ci_high"]
    if rk["ci_high"] == rk["value"]:
        assert "extended to include it" in rk["notes"]
    run_json = json.loads((out_dir / "run.json").read_text())
    assert run_json["n_registry_rows"] == len(expected) and run_json["task"] == "S2.3"
    assert run_json["counts"]["n_pool"] == 150
    assert run_json["records_check"]["checked"] is False  # synthetic cache carries no hash
    assert len(run_json["records_check"]["metadata_records_sha256"]) == 64
    for r in rows:
        if r["metric"] in ("accuracy", "auroc"):
            assert "converged=" in r["notes"]
    cfg = json.loads((out_dir / "config.json").read_text())
    assert REP.settings_sha(cfg) == rows[0]["config_sha"]

    # a second run under the same run_id is refused; --force supersedes
    with pytest.raises(RuntimeError, match="already exists"):
        REP.main(argv)
    assert REP.main(argv + ["--force"]) == 0
    forced = [r for r in R.read(registry) if "supersedes" in r.get("notes", "")]
    assert len(forced) == len(expected)


def test_new_only_registers_only_the_d034_rows_under_repr2(tmp_path):
    """``--new-only`` next to an existing original run: only the D-034 eval
    sets, under ``repr2_...``, drawn from the same row plan (so the values equal
    the ones a full run computes), and the original rows are left alone."""
    make_world(tmp_path)
    registry = tmp_path / "registry.jsonl"
    base = ["--encoder-id", "anchor_good_disco", "--outer-fold", "2", "--seed", "1", "--subsample", "150",
            "--lead-probe-records", "60", "--n-bootstrap", "10",
            "--metadata", str(tmp_path / "cache" / "metadata.parquet"), "--splits", str(tmp_path / "splits.json"),
            "--features-root", str(tmp_path / "cache" / "features"), "--registry-path", str(registry), "--quiet"]
    runs = tmp_path / "runs"
    assert REP.main(base + ["--out-dir", str(runs / "repr_anchor_good_disco_f2_s1")]) == 0
    before = list(R.read(registry))
    assert REP.main(base + ["--new-only", "--io-threads", "4",
                            "--out-dir", str(runs / "repr2_anchor_good_disco_f2_s1")]) == 0
    rows = list(R.read(registry))
    assert rows[:len(before)] == before  # append-only
    new = [r for r in rows[len(before):]]
    assert {r["run_id"] for r in new} == {"repr2_anchor_good_disco_f2_s1"}
    assert {r["eval_set"] for r in new} == set(REP.new_eval_sets()) and len(new) == 12
    full = {r["eval_set"]: r for r in before}
    for r in new:
        assert r["value"] == pytest.approx(full[r["eval_set"]]["value"], abs=1e-9), r["eval_set"]
        assert r["model"] == "anchor_good_disco" and r["split"] == "outer_fold_2" and r["seed"] == 1
        assert "task=S2.3" in r["notes"] and r["ci_low"] <= r["value"] <= r["ci_high"]
    assert new[0]["config_sha"] != before[0]["config_sha"]
    run_json = json.loads((runs / "repr2_anchor_good_disco_f2_s1" / "run.json").read_text())
    assert run_json["new_only"] is True and run_json["settings"]["probes"] == list(REP.NEW_PROBES)
    assert run_json["original_run"]["run_id"] == "repr_anchor_good_disco_f2_s1"
    assert run_json["original_run"]["first_registered"] is not None
    assert run_json["counts"]["n_content_train_pos"] > 0
    rep = json.loads((runs / "repr2_anchor_good_disco_f2_s1" / "representation.json").read_text())
    assert "interlead_cosine" not in rep["kinds"]["cls"] and "content_probe" in rep["kinds"]["cls"]
    with pytest.raises(RuntimeError, match="already exists"):
        REP.main(base + ["--new-only", "--out-dir", str(runs / "repr2_anchor_good_disco_f2_s1")])


def test_beta_none_on_the_cli(tmp_path):
    assert REP._beta_arg("none") is None and REP._beta_arg("NULL") is None and REP._beta_arg("0.25") == 0.25
    make_world(tmp_path)
    registry = tmp_path / "registry.jsonl"
    argv = ["--encoder-id", "anchor_good_disco", "--outer-fold", "0", "--seed", "0", "--subsample", "80",
            "--n-bootstrap", "3", "--objective", "finetune", "--beta", "none", "--new-only", "--kinds", "cls",
            "--metadata", str(tmp_path / "cache" / "metadata.parquet"), "--splits", str(tmp_path / "splits.json"),
            "--features-root", str(tmp_path / "cache" / "features"), "--registry-path", str(registry),
            "--out-dir", str(tmp_path / "runs" / "b"), "--quiet"]
    assert REP.main(argv) == 0
    rows = list(R.read(registry))
    assert rows and all("beta" not in r and r["objective"] == "finetune" for r in rows)


def _run_kwargs(tmp_path, **over):
    kw = dict(subsample=100, lead_probe_records=30, n_bootstrap=5,
              metadata=tmp_path / "cache" / "metadata.parquet", splits=tmp_path / "splits.json",
              features_root=tmp_path / "cache" / "features", registry_path=tmp_path / "registry.jsonl",
              out_dir=tmp_path / "runs" / "x", provisional=True, verbose=False)
    kw.update(over)
    return kw


@pytest.mark.parametrize("field", ["train", "test"])
def test_run_guards_the_content_rows_independently(tmp_path, monkeypatch, field):
    """A ``select_content_rows`` that leaks fold-k rows into the probe's
    training rows (or pool rows into its test rows) without checking must
    still be stopped by ``run()`` before anything is registered."""
    make_world(tmp_path)

    def leaky(meta, k, valid, plan):
        outer = meta["outer_fold"].to_numpy()
        if field == "train":
            train = np.union1d(plan.pool, np.flatnonzero(outer == k)[:4])
            return REP.ContentRows(train=train, test=np.asarray(plan.test))
        test = np.union1d(plan.test, plan.pool[:4])
        return REP.ContentRows(train=np.asarray(plan.pool), test=test)

    monkeypatch.setattr(REP, "select_content_rows", leaky)
    for new_only in (False, True):
        with pytest.raises(LeakageError):
            REP.run("anchor_good_disco", 1, 0, **_run_kwargs(tmp_path, new_only=new_only))
    assert not (tmp_path / "registry.jsonl").exists()
    assert not (tmp_path / "runs" / "x").exists()


@pytest.mark.parametrize("field", ["pool", "lead_probe_train"])
def test_run_leakage_guard_is_independent_of_select_rows(tmp_path, monkeypatch, field):
    """``run()`` re-checks the actual rows: a ``select_rows`` that returns fold-k
    rows in the pool (or in the lead-probe training rows) *without* calling
    the guard itself must still raise, and nothing reaches the registry."""
    make_world(tmp_path)
    real = REP.select_rows

    def leaky(meta, k, valid, **kw):
        plan = real(meta, k, valid, **kw)
        if field == "pool":
            plan.pool = np.sort(np.concatenate([plan.pool[:-5], plan.test[:5]]))
        else:
            plan.lead_probe_train = np.sort(np.concatenate([plan.lead_probe_train[:-3], plan.test[:3]]))
        return plan  # no check_disjoint here on purpose

    monkeypatch.setattr(REP, "select_rows", leaky)
    with pytest.raises(LeakageError):
        REP.run("anchor_good_disco", 1, 0, **_run_kwargs(tmp_path))
    assert not (tmp_path / "registry.jsonl").exists()
    assert not (tmp_path / "runs" / "x").exists()


def test_run_rejects_zero_bootstrap(tmp_path):
    make_world(tmp_path)
    with pytest.raises(ValueError, match="n_bootstrap"):
        REP.run("anchor_good_disco", 1, 0, **_run_kwargs(tmp_path, n_bootstrap=0))
    assert not (tmp_path / "registry.jsonl").exists()


def test_run_checks_feature_cache_record_order(tmp_path):
    """A cache whose ``signal_records_sha256`` disagrees with the metadata
    ``record`` order is refused; a matching hash is recorded as checked."""
    from src.data.signals import records_sha256
    meta = make_world(tmp_path)
    mp = tmp_path / "cache" / "features" / "anchor_good_disco" / "meta.json"
    fm = json.loads(mp.read_text())
    fm["signal_records_sha256"] = records_sha256(list(meta["record"][::-1]))
    mp.write_text(json.dumps(fm))
    with pytest.raises(ValueError, match="row-order contract"):
        REP.run("anchor_good_disco", 1, 0, **_run_kwargs(tmp_path))
    assert not (tmp_path / "registry.jsonl").exists()
    fm["signal_records_sha256"] = records_sha256(list(meta["record"]))
    mp.write_text(json.dumps(fm))
    summary = REP.run("anchor_good_disco", 1, 0, **_run_kwargs(tmp_path, kinds=["cls"]))
    assert summary["records_check"]["checked"] is True
    assert summary["records_check"]["features_records_sha256"] == summary["records_check"]["metadata_records_sha256"]
    assert json.loads((tmp_path / "runs" / "x" / "run.json").read_text())["records_check"]["checked"] is True


def test_config_sha_independent_of_path_spelling(tmp_path, monkeypatch):
    make_world(tmp_path)
    monkeypatch.chdir(tmp_path)
    a = REP.run("anchor_good_disco", 1, 0, **_run_kwargs(tmp_path, kinds=["cls"], out_dir=tmp_path / "runs" / "a"))
    b = REP.run("anchor_good_disco", 1, 0, **_run_kwargs(
        tmp_path, kinds=["cls"], out_dir=tmp_path / "runs" / "b", force=True,
        metadata="cache/metadata.parquet", splits="splits.json", features_root="cache/features"))
    assert a["config_sha"] == b["config_sha"]


def test_single_class_rbbb_skip_is_silent_when_quiet(capsys):
    meta = make_meta(200)
    meta["RBBB"] = np.where(meta["source"] == "CODE-15%", 0.0, np.nan)  # never positive
    rows = np.arange(200)
    plan = REP.RowPlan(pool=rows[:120], test=rows[120:], lead_probe_train=rows[:40],
                       n_pool_available=120, n_test_available=80)
    z = independent_block(200, seed=1)
    out = REP.compute_kind("cls", z[plan.pool], z[plan.test], np.arange(40), meta, plan,
                           seed=0, n_bootstrap=5, verbose=False)
    assert capsys.readouterr().out == ""
    assert not any(es.startswith("S23_rbbb") for es in out.results)
    assert out.extras["rbbb_decodability"]["v1"]["skipped"]
    REP.compute_kind("cls", z[plan.pool], z[plan.test], np.arange(40), meta, plan,
                     seed=0, n_bootstrap=5, verbose=True)
    assert "skipped" in capsys.readouterr().out


def test_eval_set_names_follow_architecture():
    assert REP.eval_set_name("interlead_cosine", "mean") == "S23_interlead_cosine_mean"
    # the original four keep their names and metrics (append-only registry); D-034 adds four
    assert REP.ORIGINAL_PROBES == ("interlead_cosine", "lead_identity_probe", "rbbb_decodability", "effective_rank")
    assert REP.METRIC == {"interlead_cosine": "cosine", "lead_identity_probe": "accuracy",
                          "rbbb_decodability": "auroc", "effective_rank": "rank",
                          "interlead_cosine_centred": "cosine", "lead_specific_share": "share",
                          "anisotropy": "ratio", "content_probe": "auroc"}
    assert set(REP.PROBES) == set(REP.METRIC) and REP.PROBES[:4] == REP.ORIGINAL_PROBES
    assert REP.eval_set_name("interlead_cosine_centred", "cls") == "S23_interlead_cosine_centred_cls"
    assert REP.content_eval_set("all", "cls") == "S23_content_probe_cls"
    assert REP.content_eval_set("near_normal", "mean") == "S23_content_probe_near_normal_mean"
    assert REP.content_eval_set("abnormal", "cls") == "S23_content_probe_abnormal_cls"
    assert set(REP.new_eval_sets(["cls"])) == {
        "S23_interlead_cosine_centred_cls", "S23_lead_specific_share_cls", "S23_anisotropy_cls",
        "S23_content_probe_cls", "S23_content_probe_near_normal_cls", "S23_content_probe_abnormal_cls"}
    with pytest.raises(ValueError):
        REP.eval_set_name("nope", "cls")
    with pytest.raises(ValueError):
        REP.content_eval_set("nope", "cls")
    assert REP.LEAD_NAMES[REP.V1] == "V1" and REP.V1 == 6
