"""S1.2 acceptance tests for the P1 acquisition-corruption suite.

Every corruption is checked against a synthetic 12-lead signal of known
spectral content -- a 1.2 Hz pseudo-QRS train plus a 10 Hz tone at 400 Hz for
10 s -- by looking at the rfft power of the *added* component ``y - x``. The
acceptance line in PLAN.md S1.2 is "each corruption unit-tested against a
synthetic signal of known spectral content"; this file is that test. It also
pins the determinism and tier-ordering properties that S2.4 / S4.2 rely on,
and the fs = 500 Hz path.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.compass import p1_corruptions as P

FS = 400
DUR_S = 10.0
T = int(FS * DUR_S)


@pytest.fixture(scope="module")
def clean():
    """1.2 Hz Gaussian-pulse train (10 ms sigma) + 10 Hz tone, 12 leads with
    distinct amplitudes and a small DC offset so per-lead centring matters."""
    t = np.arange(T) / FS
    pulses = np.zeros(T)
    for centre in np.arange(0.2, DUR_S, 1 / 1.2):
        pulses += np.exp(-0.5 * ((t - centre) / 0.01) ** 2)
    base = 1.0 * pulses + 0.2 * np.sin(2 * np.pi * 10.0 * t)
    gains = np.linspace(0.6, 1.4, P.N_LEADS)
    offsets = np.linspace(-0.05, 0.05, P.N_LEADS)
    return (base[:, None] * gains[None, :] + offsets[None, :]).astype(np.float64)


def band_power(d: np.ndarray, fs: int, lo: float, hi: float, window: bool = True) -> float:
    """Power of d (summed over leads) in [lo, hi) Hz via rfft; Hann window by
    default to keep leakage from smearing narrow-band checks."""
    w = np.hanning(d.shape[0]) if window else np.ones(d.shape[0])
    spec = np.abs(np.fft.rfft(d * w[:, None], axis=0)) ** 2
    f = np.fft.rfftfreq(d.shape[0], 1 / fs)
    sel = (f >= lo) & (f < hi)
    return float(spec[sel].sum())


def peak_amplitude(d: np.ndarray, fs: int, f_hz: float, lead: int = 0) -> float:
    """Amplitude of a tone at an exact bin frequency (no window)."""
    spec = np.fft.rfft(d[:, lead])
    f = np.fft.rfftfreq(d.shape[0], 1 / fs)
    k = int(np.argmin(np.abs(f - f_hz)))
    return 2 * np.abs(spec[k]) / d.shape[0]


# --- contract -------------------------------------------------------------


@pytest.mark.parametrize("name", list(P.CORRUPTIONS))
@pytest.mark.parametrize("tier", P.TIERS)
def test_shape_fs_dtype_contract(clean, name, tier):
    y, fs_out = P.CORRUPTIONS[name](tier, P.make_rng(1))(clean, FS)
    assert y.shape == clean.shape
    assert fs_out == FS
    assert y.dtype == clean.dtype
    assert np.all(np.isfinite(y))
    y32, _ = P.CORRUPTIONS[name](tier, P.make_rng(1))(clean.astype(np.float32), FS)
    assert y32.dtype == np.float32


def test_input_validation(clean):
    c = P.LeadDropout(1, P.make_rng(0))
    with pytest.raises(ValueError):
        c(clean.T, FS)  # transposed [12, T]
    with pytest.raises(ValueError):
        c(clean, 0)
    with pytest.raises(ValueError):
        P.LeadDropout(4, P.make_rng(0))
    with pytest.raises(TypeError):
        P.LeadDropout(1, np.random.RandomState(0))


# --- Powerline ------------------------------------------------------------


@pytest.mark.parametrize("cls", [P.Powerline50, P.Powerline60])
@pytest.mark.parametrize("tier", P.TIERS)
def test_powerline_spectrum_and_snr(clean, cls, tier):
    c = cls(tier, P.make_rng(7))
    y, _ = c(clean, FS)
    d = y - clean
    f0 = cls.f0
    a1, a2, a3 = (peak_amplitude(d, FS, k * f0) for k in (1, 2, 3))
    assert a2 / a1 == pytest.approx(0.5, rel=0.02)
    assert a3 / a1 == pytest.approx(1 / 3, rel=0.02)
    assert a1 == pytest.approx(c.last_amplitude_mv, rel=0.01)
    # the three tones carry essentially all the added power
    tones = sum(band_power(d, FS, k * f0 - 1, k * f0 + 1) for k in (1, 2, 3))
    assert tones / band_power(d, FS, 0, FS / 2) > 0.99
    assert abs(P.snr_db(clean, y) - cls.SNR_DB[tier]) < 1.0
    # one phase, identical on every lead
    assert np.allclose(d, d[:, :1])


def test_powerline_f0_argument_and_nyquist_guard(clean):
    y50, _ = P.Powerline(1, P.make_rng(3), f0=50)(clean, FS)
    y60, _ = P.Powerline(1, P.make_rng(3), f0=60)(clean, FS)
    assert peak_amplitude(y50 - clean, FS, 50) > 10 * peak_amplitude(y60 - clean, FS, 50)
    with pytest.raises(ValueError):
        P.Powerline(1, P.make_rng(0), f0=70)
    with pytest.raises(ValueError):
        P.Powerline60(1, P.make_rng(0))(clean, 300)  # 180 Hz > Nyquist


# --- BaselineWander -------------------------------------------------------


@pytest.mark.parametrize("tier", P.TIERS)
def test_baseline_wander_is_low_frequency(clean, tier):
    c = P.BaselineWander(tier, P.make_rng(11))
    y, _ = c(clean, FS)
    d = y - clean
    total = band_power(d, FS, 0, FS / 2)
    assert band_power(d, FS, 0, 0.6) / total > 0.99  # 0.5 Hz + one bin of leakage
    assert band_power(d, FS, 1.0, FS / 2) / total < 0.01
    assert np.all((c.last_freqs_hz >= 0.05) & (c.last_freqs_hz <= 0.5))
    # peak amplitude per lead ~ tier x std (within the +-10 % jitter)
    ratio = np.abs(d).max(axis=0) / clean.std(axis=0)
    assert np.all(ratio >= 0.89 * c.AMPLITUDE_REL_STD[tier])
    assert np.all(ratio <= 1.11 * c.AMPLITUDE_REL_STD[tier])


# --- EMGBurst -------------------------------------------------------------


@pytest.mark.parametrize("tier", P.TIERS)
def test_emg_burst_band_time_and_snr(clean, tier):
    c = P.EMGBurst(tier, P.make_rng(5))
    y, _ = c(clean, FS)
    d = y - clean
    inside = np.zeros(T, dtype=bool)
    for s, e in c.last_bursts:
        assert 0.3 * FS - 1 <= e - s <= 1.5 * FS + 1
        inside[s:e] = True
    assert 1 <= len(c.last_bursts) <= 3
    # confined in time: untouched outside the bursts, active inside
    assert np.array_equal(d[~inside], np.zeros_like(d[~inside]))
    assert np.abs(d[inside]).max() > 0
    # band-limited: most added power in 20-150 Hz (Butterworth skirts leak a little)
    dd = d[inside]
    assert band_power(dd, FS, 20, 150) / band_power(dd, FS, 0, FS / 2) > 0.9
    assert band_power(dd, FS, 0, 5) / band_power(dd, FS, 0, FS / 2) < 0.01
    assert abs(P.snr_db(clean, y, mask=inside) - c.SNR_DB[tier]) < 1.0


def test_emg_burst_rejects_short_input():
    """sosfiltfilt would raise an opaque padlen error for T <= 27."""
    short = np.zeros((P.EMGBurst.MIN_SAMPLES - 1, P.N_LEADS)) + np.arange(P.N_LEADS)
    with pytest.raises(ValueError, match="EMGBurst needs at least"):
        P.EMGBurst(1, P.make_rng(0))(short, FS)
    y, _ = P.EMGBurst(1, P.make_rng(0))(np.tile(short[:1], (P.EMGBurst.MIN_SAMPLES, 1)), FS)
    assert y.shape == (P.EMGBurst.MIN_SAMPLES, P.N_LEADS)


def test_emg_burst_leads_independent(clean):
    c = P.EMGBurst(3, P.make_rng(5))
    y, _ = c(clean, FS)
    d = y - clean
    assert not np.allclose(d[:, 0], d[:, 1])


# --- ResampleRoundTrip ----------------------------------------------------


def test_resample_tier_tables():
    R = P.ResampleRoundTrip
    assert R.rates_for_tier(400, 1) == (500, 300)
    assert R.rates_for_tier(400, 2) == (600, 250)
    assert R.rates_for_tier(400, 3) == (1000,)
    assert R.rates_for_tier(500, 1) == (600,)
    assert R.rates_for_tier(500, 2) == (300,)
    assert R.rates_for_tier(500, 3) == (250, 1000)
    with pytest.raises(ValueError):
        R.rates_for_tier(400, 4)


@pytest.mark.parametrize("fs", [400, 500])
def test_resample_tiers_pairwise_disjoint(fs):
    """PTB-XL (500 Hz) is the whole negative class: if two tiers coincided at
    500 Hz their registry cells would differ only on the 400 Hz records, i.e.
    on source/label rather than severity (project constraint 3)."""
    R = P.ResampleRoundTrip
    sets = [set(R.rates_for_tier(fs, t)) for t in P.TIERS]
    assert all(sets)
    for i in range(3):
        for j in range(i + 1, 3):
            assert sets[i] != sets[j]
            assert not (sets[i] & sets[j])
    assert set().union(*sets) == set(R.CANDIDATE_RATES) - {fs}
    # severity ordering: every tier-(k+1) rate is at least as far (in log ratio) as every tier-k rate
    dist = lambda r: abs(np.log(r / fs))  # noqa: E731
    for k in range(2):
        assert max(map(dist, sets[k])) <= min(map(dist, sets[k + 1]))


@pytest.mark.parametrize("tier", P.TIERS)
@pytest.mark.parametrize("seed", [0, 1])
def test_resample_round_trip_preserves_signal(clean, tier, seed):
    c = P.ResampleRoundTrip(tier, P.make_rng(seed))
    y, fs_out = c(clean, FS)
    assert fs_out == FS
    assert y.shape == clean.shape
    assert c.last_rate in P.ResampleRoundTrip.rates_for_tier(FS, tier)
    a_x, a_y = peak_amplitude(clean, FS, 10.0), peak_amplitude(y, FS, 10.0)
    assert a_y == pytest.approx(a_x, rel=0.02)
    # the 1.2 Hz pulse train survives; correlation stays very high
    for lead in (0, 11):
        r = np.corrcoef(clean[:, lead], y[:, lead])[0, 1]
        assert r > 0.99
    assert not np.array_equal(y, clean)  # the round trip does perturb


# --- CalibrationScale -----------------------------------------------------


@pytest.mark.parametrize("tier", P.TIERS)
def test_calibration_scale_is_exact(clean, tier):
    c = P.CalibrationScale(tier, P.make_rng(2))
    y, _ = c(clean, FS)
    s = c.last_scale
    a = c.HALF_RANGE[tier]
    assert np.all((s >= 1 - a) & (s <= 1 + a))
    assert np.array_equal(y, clean * s[None, :])
    if tier < 3:
        assert np.all(s == s[0])  # one global gain
    else:
        assert len(np.unique(s)) == P.N_LEADS  # per-lead gains


def test_calibration_scale_per_lead_override(clean):
    c = P.CalibrationScale(1, P.make_rng(2), per_lead=True)
    c(clean, FS)
    assert len(np.unique(c.last_scale)) == P.N_LEADS


# --- LeadDropout ----------------------------------------------------------


@pytest.mark.parametrize("tier", P.TIERS)
def test_lead_dropout_zeroes_exactly_k(clean, tier):
    c = P.LeadDropout(tier, P.make_rng(9))
    y, _ = c(clean, FS)
    zero_cols = np.where(~y.any(axis=0))[0]
    assert len(zero_cols) == tier
    assert np.array_equal(zero_cols, c.last_dropped)
    kept = np.setdiff1d(np.arange(P.N_LEADS), zero_cols)
    assert np.array_equal(y[:, kept], clean[:, kept])


# --- determinism and tier ordering ---------------------------------------


@pytest.mark.parametrize("name", list(P.CORRUPTIONS))
def test_determinism_given_seed(clean, name):
    cls = P.CORRUPTIONS[name]
    y1, _ = cls(2, P.make_rng(42))(clean, FS)
    y2, _ = cls(2, P.make_rng(42))(clean, FS)
    assert np.array_equal(y1, y2)
    # a different seed gives a different realisation for every stochastic corruption
    y3, _ = cls(2, P.make_rng(43))(clean, FS)
    if name != P.ResampleRoundTrip.name:  # two candidate rates only; may coincide
        assert not np.array_equal(y1, y3)


@pytest.mark.parametrize("name", P.NOISE_CORRUPTIONS)
def test_tier_monotonicity(clean, name):
    cls = P.CORRUPTIONS[name]
    rms = []
    for tier in P.TIERS:
        y, _ = cls(tier, P.make_rng(123))(clean, FS)
        rms.append(np.sqrt(np.mean((y - clean) ** 2)))
    assert rms[0] < rms[1] < rms[2]


@pytest.mark.parametrize("name", list(P.CORRUPTIONS))
def test_tiers_are_nested_for_fixed_seed(clean, name):
    """Module contract: a fixed seed gives nested realisations across tiers
    for every corruption, not only the noise ones."""
    cls = P.CORRUPTIONS[name]
    runs = {t: cls(t, P.make_rng(321)) for t in P.TIERS}
    ys = {t: runs[t](clean, FS)[0] for t in P.TIERS}
    if name in P.NOISE_CORRUPTIONS:
        d1, d3 = ys[1] - clean, ys[3] - clean
        nz = np.abs(d1) > 1e-12
        ratio = d3[nz] / d1[nz]
        assert np.allclose(ratio, ratio[0])
    elif name == P.LeadDropout.name:
        assert set(runs[1].last_dropped) < set(runs[2].last_dropped) < set(runs[3].last_dropped)
    elif name == P.CalibrationScale.name:
        u = (runs[3].last_scale - 1.0) / P.CalibrationScale.HALF_RANGE[3]
        for t in (1, 2):
            assert runs[t].last_scale[0] == pytest.approx(1.0 + P.CalibrationScale.HALF_RANGE[t] * u[0])
    else:  # resample: same stream indexes disjoint rate sets
        assert runs[1].last_rate != runs[3].last_rate


def test_make_rng_is_stable_and_keyed():
    a = P.make_rng(5, "emg_burst", 2).integers(1 << 30)
    b = P.make_rng(5, "emg_burst", 2).integers(1 << 30)
    c = P.make_rng(5, "emg_burst", 3).integers(1 << 30)
    d = P.make_rng(6, "emg_burst", 2).integers(1 << 30)
    assert a == b and a != c and a != d
    assert P.record_seed_from_id("code_15/1234567") == P.record_seed_from_id("code_15/1234567")
    assert P.record_seed_from_id("code_15/1") != P.record_seed_from_id("code_15/2")
    seeds = {P.record_seed_from_id(f"code_15/{i}") for i in range(20000)}
    assert len(seeds) == 20000  # 64-bit key: no collisions on a 20k probe
    assert all(0 <= v < 2 ** 64 for v in seeds) and max(seeds) >= 2 ** 32
    with pytest.raises(ValueError):
        P.make_rng(-1)


# --- suite ----------------------------------------------------------------


def test_apply_suite_covers_every_cell_and_is_deterministic(clean):
    seed = P.record_seed_from_id("samitrop/42")
    out1 = P.apply_suite(clean, FS, P.make_rng(seed))
    out2 = P.apply_suite(clean, FS, P.make_rng(seed))
    assert set(out1) == {(n, t) for n in P.CORRUPTIONS for t in P.TIERS}
    for key, (y, fs_out) in out1.items():
        assert y.shape == clean.shape and fs_out == FS
        assert np.array_equal(y, out2[key][0])
    # nested tiers: powerline tiers share one phase, so the added waveforms are proportional
    d1 = out1[("powerline_50", 1)][0] - clean
    d3 = out1[("powerline_50", 3)][0] - clean
    assert np.allclose(d3 / d1, (d3 / d1)[0, 0])
    with pytest.raises(KeyError):
        P.apply_suite(clean, FS, P.make_rng(0), names=["nope"])
    sub = P.apply_suite(clean, FS, P.make_rng(0), names=["lead_dropout"], tiers=(1,))
    assert list(sub) == [("lead_dropout", 1)]


def test_describe_suite_and_eval_set_names():
    desc = P.describe_suite()
    assert set(desc) == set(P.CORRUPTIONS)
    assert desc["powerline_60"][3] == {"f0_hz": 60, "snr_db": 15.0,
                                       "harmonic_amplitudes": (1.0, 0.5, 1 / 3),
                                       "snr_defined_at": P.SNR_DEFINED_AT}
    assert "before anchor preprocessing" in P.SNR_DEFINED_AT
    assert desc["emg_burst"][2]["snr_db_in_burst"] == 18.0  # in-burst, not record SNR
    assert desc["emg_burst"][2]["snr_defined_at"] == P.SNR_DEFINED_AT
    assert desc["resample"][3] == {"rates_at_400": (1000,), "rates_at_500": (250, 1000),
                                   "tier_rule": P.ResampleRoundTrip.TIER_RULE}
    assert desc["baseline_wander"][1]["amplitude_rel_std"] == 0.1
    assert desc["calibration"][2]["scale_range"] == (0.8, 1.2)
    assert desc["lead_dropout"][3]["n_dropped"] == 3
    assert P.eval_set_name("emg_burst", 2) == "P1_emg_burst_s2"


# --- 500 Hz path ---------------------------------------------------------


def test_suite_runs_at_500hz():
    fs = 500
    t = np.arange(10 * fs) / fs
    x = np.tile((np.sin(2 * np.pi * 10 * t) + 0.5 * np.sin(2 * np.pi * 1.2 * t))[:, None],
                (1, P.N_LEADS))
    out = P.apply_suite(x, fs, P.make_rng(1))
    for (name, tier), (y, fs_out) in out.items():
        assert y.shape == x.shape and fs_out == fs and np.all(np.isfinite(y))
    y60, _ = P.Powerline60(3, P.make_rng(1))(x, fs)
    assert peak_amplitude(y60 - x, fs, 180.0) > 0  # 3rd harmonic below Nyquist at 500 Hz
    assert abs(P.snr_db(x, y60) - 15.0) < 1.0
