"""P1 -- acquisition-corruption suite (PLAN.md S1.2).

What
----
Six corruptions that imitate the acquisition-side perturbations the Challenge
organisers documented for the hidden test cohorts: sampling-rate round trips,
mains interference with harmonics, baseline wander, EMG bursts, calibration
gain error and lead dropout. Each has three severity tiers whose exact
parameters are class attributes, so the paper can cite them and
``describe_suite()`` can render them into a table.

Why
---
Our CinC entry lost 0.14 TPR@5% between validation and hidden test. P1 is the
most faithful proxy for that gap we can build from the training corpora alone:
corrupt held-out records, measure ``delta_tpr_at_5 = TPR(clean) - TPR(corrupt)``
and select checkpoints on the *worst* (corruption, tier) cell rather than the
mean (project rule 6). The same transformation family is what S4.2 aligns
against -- synthesised variation rather than the observed acquisition
variables, because those are label-informative (project constraint 3).

Contract
--------
* Input ``x``: float array ``[T, 12]`` in physical units (mV) at the native
  rate ``fs`` (400 or 500 Hz), *before* the anchor's preprocessing.
* ``Corruption(severity, rng)(x, fs) -> (y, fs_out)``; every corruption here
  returns ``fs_out == fs`` and ``y.shape == x.shape``. Output keeps the input's
  floating dtype (computation is float64).
* Noise levels are set from a target SNR in dB relative to the per-record
  signal power ``P_x = mean(x_ac ** 2)`` over all samples and leads, where
  ``x_ac`` is ``x`` with the per-lead mean removed. The same definition is used
  by ``snr_db`` so tests and the paper agree.
* Randomness comes only from the supplied ``numpy.random.Generator``, and
  the draws inside each corruption do not depend on the tier, so a fixed
  seed gives nested realisations across tiers: the noise corruptions share
  one waveform scaled up, ``LeadDropout`` tier k drops the first k leads of
  one permutation, ``CalibrationScale`` scales one [12] unit draw by the
  tier's half-range, and ``ResampleRoundTrip`` tiers are disjoint rate sets
  indexed by the same stream. ``make_rng`` derives a generator from a record
  seed so corruption is reproducible per record.
* SNR-defined corruptions (``Powerline``, ``EMGBurst``) set their level at
  the native ``fs`` *before* the anchor's preprocessing. The anchor
  Fourier-resamples to its target rate (``team/data.py``), which discards
  content above the target Nyquist (e.g. the 180 Hz mains harmonic), so the
  realised post-preprocessing SNR can be higher than the nominal tier value.
  S2.4 reports the nominal value and says so; ``describe_suite`` carries the
  note under ``snr_defined_at``.

Pure numpy/scipy; no torch.
"""

from __future__ import annotations

import hashlib
import math
import zlib
from typing import Dict, List, Sequence, Tuple, Type

import numpy as np
from scipy import signal as sps

N_LEADS = 12
TIERS: Tuple[int, int, int] = (1, 2, 3)
SUITE_SEED = 20260923  # namespace for make_rng; matches the frozen-split seed
# Where the SNR of Powerline / EMGBurst is defined (see module docstring).
SNR_DEFINED_AT = "native fs, before anchor preprocessing (nominal, not post-resampling)"

# Standard WFDB lead order of the Challenge records. Leads 2..5 (III, aVR, aVL,
# aVF) are linear combinations of I and II on a real recorder, so dropping I or
# II on hardware would also corrupt them; here each lead is an independent
# channel of the array and LeadDropout zeroes exactly k of them. Documented,
# not special-cased (S1.2 spec).
LEAD_NAMES = ("I", "II", "III", "aVR", "aVL", "aVF",
              "V1", "V2", "V3", "V4", "V5", "V6")

Array = np.ndarray
Result = Tuple[Array, int]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _check_input(x: Array, fs: int) -> Array:
    """Validate the [T, 12] float contract and return a float64 working copy."""
    if not isinstance(x, np.ndarray) or x.ndim != 2 or x.shape[1] != N_LEADS:
        raise ValueError(f"expected float array [T, {N_LEADS}], got "
                         f"{getattr(x, 'shape', type(x))}")
    if x.shape[0] < 2:
        raise ValueError("signal needs at least two samples")
    if not (isinstance(fs, (int, np.integer)) and fs > 0):
        raise ValueError(f"fs must be a positive int, got {fs!r}")
    if not np.all(np.isfinite(x)):
        raise ValueError("signal contains non-finite values")
    return np.asarray(x, dtype=np.float64)


def _restore_dtype(y: Array, like: Array) -> Array:
    """Return y in the input's floating dtype (float64 if input was integer)."""
    dt = like.dtype if np.issubdtype(like.dtype, np.floating) else np.float64
    return y.astype(dt, copy=False)


def signal_power(x: Array) -> float:
    """Per-record AC power: mean square over all samples and leads after
    removing each lead's mean. This is the reference for every SNR here."""
    x = np.asarray(x, dtype=np.float64)
    ac = x - x.mean(axis=0, keepdims=True)
    return float(np.mean(ac ** 2))


def snr_db(x: Array, y: Array, mask: Array | None = None) -> float:
    """Achieved SNR in dB of corrupted ``y`` against clean ``x``.

    Noise is ``y - x``; its power is averaged over ``mask`` (a boolean [T]
    vector) when given, otherwise over the whole record. Signal power is
    always the whole-record ``signal_power(x)`` -- that is how the burst SNR
    of EMGBurst is defined.
    """
    x = np.asarray(x, dtype=np.float64)
    d = np.asarray(y, dtype=np.float64) - x
    if mask is not None:
        d = d[np.asarray(mask, dtype=bool)]
    p_n = float(np.mean(d ** 2))
    if p_n == 0.0:
        return math.inf
    return 10.0 * math.log10(signal_power(x) / p_n)


def make_rng(record_seed: int, name: str = "", tier: int = 0) -> np.random.Generator:
    """Deterministic generator for one (record, corruption, tier) cell.

    ``record_seed`` is any non-negative int identifying the record (use
    ``record_seed_from_id`` for a path string). ``name`` is hashed with CRC32
    rather than Python's salted ``hash`` so the stream is stable across
    processes. Keying on tier is optional: ``apply_suite`` keys on the record
    only and spawns per-cell streams from that, so the nested-tier property
    (see module docstring) holds within one suite call.
    """
    if record_seed < 0:
        raise ValueError("record_seed must be non-negative")
    key = [SUITE_SEED, int(record_seed), zlib.crc32(name.encode("utf-8")), int(tier)]
    return np.random.default_rng(np.random.SeedSequence(key))


def record_seed_from_id(record: str) -> int:
    """Stable 64-bit seed from a record id such as ``code_15/1234567``.

    BLAKE2b rather than CRC32: a 32-bit key would give roughly a dozen
    colliding pairs across the ~345k CODE-15% records, i.e. shared corruption
    realisations. Harmless for validity but not a unique key;
    ``SeedSequence`` accepts arbitrary ints so 64 bits cost nothing.
    """
    digest = hashlib.blake2b(record.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


# --------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------


class Corruption:
    """Base: validates the tier and holds the generator. Subclasses implement
    ``_apply(x64, fs) -> y64`` on a float64 working copy."""

    name: str = "corruption"

    def __init__(self, severity: int, rng: np.random.Generator):
        if severity not in TIERS:
            raise ValueError(f"severity must be one of {TIERS}, got {severity!r}")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        self.severity = int(severity)
        self.rng = rng

    def __call__(self, x: Array, fs: int) -> Result:
        x64 = _check_input(x, fs)
        y = self._apply(x64, int(fs))
        return _restore_dtype(y, x), int(fs)

    def _apply(self, x: Array, fs: int) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError

    @classmethod
    def parameters(cls, severity: int) -> Dict[str, object]:
        """Tier parameters as a flat dict, for tables. Subclasses override."""
        return {}

    def __repr__(self) -> str:
        return f"{type(self).__name__}(severity={self.severity})"


# --------------------------------------------------------------------------
# 1. resampling round trip
# --------------------------------------------------------------------------


class ResampleRoundTrip(Corruption):
    """Resample ``fs -> f_mid -> fs`` with ``scipy.signal.resample_poly``.

    Candidates in ``CANDIDATE_RATES`` (excluding ``fs`` itself) are ranked by
    ``|log(r / fs)|``. Tier 3 is the farthest candidate(s), ties included; the
    rest are split at the median into tier 1 (nearer half) and tier 2
    (farther half). The tiers are therefore pairwise disjoint at *both*
    native rates: at 400 Hz (500, 300) / (600, 250) / (1000,); at 500 Hz
    (600,) / (300,) / (250, 1000). Why this rule: a nearest-pair-per-side
    rule made tiers 2 and 3 coincide at 500 Hz, and PTB-XL (500 Hz) is the
    entire negative class, so the s2 -> s3 step of the robustness curve would
    have measured source rather than severity (project constraint 3). The
    intermediate rate is drawn uniformly from the tier's set; the output is
    cropped or edge-padded to exactly ``T`` samples so the array contract
    holds. ``last_rate`` records the intermediate rate of the last call.
    """

    name = "resample"
    CANDIDATE_RATES: Tuple[int, ...] = (250, 300, 500, 600, 1000)
    TIER_RULE: str = ("candidates ranked by |log(r/fs)|; tier 3 = farthest (ties "
                      "included), remainder split at the median into tiers 1 and "
                      "2; tiers pairwise disjoint at 400 and 500 Hz")

    @classmethod
    def rates_for_tier(cls, fs: int, severity: int) -> Tuple[int, ...]:
        """Intermediate rates of one tier at ``fs`` (rule in the class docstring)."""
        if severity not in TIERS:
            raise ValueError(f"severity must be one of {TIERS}, got {severity!r}")
        ranked = sorted((abs(math.log(r / fs)), r) for r in cls.CANDIDATE_RATES if r != fs)
        if len(ranked) < 3:
            raise ValueError(f"need at least three candidate rates other than fs={fs}")
        d_max = ranked[-1][0]
        far = tuple(r for d, r in ranked if d == d_max)
        near = [r for d, r in ranked if d != d_max]
        half = (len(near) + 1) // 2
        tiers = {1: tuple(near[:half]), 2: tuple(near[half:]), 3: far}
        if not all(tiers.values()):
            raise ValueError(f"cannot form three non-empty tiers at fs={fs}")
        return tiers[severity]

    @classmethod
    def parameters(cls, severity: int) -> Dict[str, object]:
        return {"rates_at_400": cls.rates_for_tier(400, severity),
                "rates_at_500": cls.rates_for_tier(500, severity),
                "tier_rule": cls.TIER_RULE}

    def _apply(self, x: Array, fs: int) -> Array:
        rates = self.rates_for_tier(fs, self.severity)
        f_mid = int(rates[self.rng.integers(len(rates))])
        self.last_rate = f_mid
        g = math.gcd(f_mid, fs)
        up, down = f_mid // g, fs // g
        mid = sps.resample_poly(x, up, down, axis=0, padtype="line")
        y = sps.resample_poly(mid, down, up, axis=0, padtype="line")
        T = x.shape[0]
        if y.shape[0] > T:
            y = y[:T]
        elif y.shape[0] < T:
            y = np.concatenate([y, np.repeat(y[-1:], T - y.shape[0], axis=0)])
        return y


# --------------------------------------------------------------------------
# 2. powerline interference
# --------------------------------------------------------------------------


class Powerline(Corruption):
    """Mains interference: ``A [sin(w t + p) + 1/2 sin(2 w t + p) + 1/3 sin(3 w t + p)]``
    with one random phase ``p ~ U[0, 2 pi)`` shared by all leads and harmonics,
    identical on every lead. ``A`` is set so the added power meets the tier's
    SNR relative to ``signal_power(x)``: the three-tone power is
    ``A^2 / 2 * (1 + 1/4 + 1/9)``. Construct with ``f0`` in {50, 60}; the
    ``Powerline50`` / ``Powerline60`` subclasses fix it for the suite. The SNR
    is defined at the native ``fs`` *before* the anchor's preprocessing: the
    anchor Fourier-resamples to its target rate, and if that is below 360 Hz
    the 180 Hz third harmonic of the 60 Hz variant is discarded, so the
    realised post-preprocessing SNR is higher than nominal. S2.4 reports the
    nominal value and says so.
    """

    name = "powerline"
    SNR_DB: Dict[int, float] = {1: 30.0, 2: 22.5, 3: 15.0}
    HARMONIC_AMPLITUDES: Tuple[float, float, float] = (1.0, 0.5, 1.0 / 3.0)
    f0: int = 50

    def __init__(self, severity: int, rng: np.random.Generator, f0: int | None = None):
        super().__init__(severity, rng)
        if f0 is not None:
            self.f0 = int(f0)
        if self.f0 not in (50, 60):
            raise ValueError(f"f0 must be 50 or 60 Hz, got {self.f0}")

    @classmethod
    def parameters(cls, severity: int) -> Dict[str, object]:
        return {"f0_hz": cls.f0, "snr_db": cls.SNR_DB[severity],
                "harmonic_amplitudes": cls.HARMONIC_AMPLITUDES,
                "snr_defined_at": SNR_DEFINED_AT}

    def _apply(self, x: Array, fs: int) -> Array:
        if 3 * self.f0 >= fs / 2:
            raise ValueError(f"3rd harmonic {3 * self.f0} Hz above Nyquist at fs={fs}")
        phase = self.rng.uniform(0.0, 2.0 * np.pi)
        t = np.arange(x.shape[0]) / fs
        tone = np.zeros(x.shape[0])
        for k, a_k in enumerate(self.HARMONIC_AMPLITUDES, start=1):
            tone += a_k * np.sin(2.0 * np.pi * k * self.f0 * t + phase)
        p_tone_unit = 0.5 * sum(a * a for a in self.HARMONIC_AMPLITUDES)
        p_noise = signal_power(x) / (10.0 ** (self.SNR_DB[self.severity] / 10.0))
        amp = math.sqrt(p_noise / p_tone_unit)
        self.last_amplitude_mv = amp
        return x + (amp * tone)[:, None]


class Powerline50(Powerline):
    name = "powerline_50"
    f0 = 50


class Powerline60(Powerline):
    name = "powerline_60"
    f0 = 60


# --------------------------------------------------------------------------
# 3. baseline wander
# --------------------------------------------------------------------------


class BaselineWander(Corruption):
    """Sum of 1-3 sinusoids at ``f ~ U[0.05, 0.5]`` Hz with random phases,
    normalised to unit peak and scaled per lead to ``AMPLITUDE_REL_STD[tier]``
    times that lead's standard deviation, with a per-lead gain jitter
    ``U[1 - JITTER, 1 + JITTER]``. The waveform (frequencies and phases) is
    shared across leads, as respiration and electrode drift largely are; only
    the gain differs.
    """

    name = "baseline_wander"
    AMPLITUDE_REL_STD: Dict[int, float] = {1: 0.1, 2: 0.3, 3: 0.6}
    FREQ_RANGE_HZ: Tuple[float, float] = (0.05, 0.5)
    N_SINUSOIDS: Tuple[int, int] = (1, 3)
    JITTER: float = 0.1

    @classmethod
    def parameters(cls, severity: int) -> Dict[str, object]:
        return {"amplitude_rel_std": cls.AMPLITUDE_REL_STD[severity],
                "freq_range_hz": cls.FREQ_RANGE_HZ, "n_sinusoids": cls.N_SINUSOIDS,
                "per_lead_jitter": cls.JITTER}

    def _apply(self, x: Array, fs: int) -> Array:
        n = int(self.rng.integers(self.N_SINUSOIDS[0], self.N_SINUSOIDS[1] + 1))
        freqs = self.rng.uniform(*self.FREQ_RANGE_HZ, size=n)
        phases = self.rng.uniform(0.0, 2.0 * np.pi, size=n)
        jitter = self.rng.uniform(1.0 - self.JITTER, 1.0 + self.JITTER, size=N_LEADS)
        self.last_freqs_hz = freqs
        t = np.arange(x.shape[0]) / fs
        w = np.zeros(x.shape[0])
        for f, p in zip(freqs, phases):
            w += np.sin(2.0 * np.pi * f * t + p)
        peak = np.max(np.abs(w))
        if peak > 0:
            w = w / peak
        amp = self.AMPLITUDE_REL_STD[self.severity] * x.std(axis=0) * jitter
        return x + w[:, None] * amp[None, :]


# --------------------------------------------------------------------------
# 4. EMG bursts
# --------------------------------------------------------------------------


class EMGBurst(Corruption):
    """Muscle artefact: white noise band-limited to ``BAND_HZ`` with a
    zero-phase 4th-order Butterworth (``sosfiltfilt``), independent per lead,
    gated by 1-3 bursts of ``U[0.3, 1.5]`` s at random onsets (bursts may
    overlap; the gate is their union) with ``RAMP_S`` raised-cosine edges. The
    noise is scaled so its power *inside the gate* meets the tier's SNR
    relative to the whole-record signal power; outside the gate the record is
    untouched. ``last_bursts`` holds the (start, end) sample indices of the
    last call. The upper edge is capped at ``0.45 fs`` for safety; at the
    native 400/500 Hz the band is exactly 20-150 Hz. The tier SNR is
    *in-burst* (``snr_db_in_burst`` in the parameter table): the record-level
    SNR is higher by the gate's duty cycle (roughly 38/31/25 dB on a 10 s
    SaMi-Trop record), so S2.4 must label it as in-burst. Records shorter than
    ``MIN_SAMPLES`` are rejected up front: ``sosfiltfilt`` needs more than its
    default ``padlen`` (27 for this filter) samples and would otherwise raise
    an opaque error.
    """

    name = "emg_burst"
    SNR_DB: Dict[int, float] = {1: 25.0, 2: 18.0, 3: 12.0}
    MIN_SAMPLES: int = 32
    BAND_HZ: Tuple[float, float] = (20.0, 150.0)
    FILTER_ORDER: int = 4
    N_BURSTS: Tuple[int, int] = (1, 3)
    BURST_S: Tuple[float, float] = (0.3, 1.5)
    RAMP_S: float = 0.02

    @classmethod
    def parameters(cls, severity: int) -> Dict[str, object]:
        return {"snr_db_in_burst": cls.SNR_DB[severity], "band_hz": cls.BAND_HZ,
                "filter_order": cls.FILTER_ORDER, "n_bursts": cls.N_BURSTS,
                "burst_s": cls.BURST_S, "snr_defined_at": SNR_DEFINED_AT}

    def gate(self, T: int, fs: int) -> Tuple[Array, List[Tuple[int, int]]]:
        """Draw the burst envelope: returns (envelope [T], list of (start, end))."""
        n = int(self.rng.integers(self.N_BURSTS[0], self.N_BURSTS[1] + 1))
        lengths = np.round(self.rng.uniform(*self.BURST_S, size=n) * fs).astype(int)
        lengths = np.clip(lengths, 2, T)
        starts = np.array([int(self.rng.integers(0, T - L + 1)) for L in lengths])
        env = np.zeros(T)
        ramp = max(1, int(round(self.RAMP_S * fs)))
        bursts: List[Tuple[int, int]] = []
        for s, L in zip(starts, lengths):
            r = min(ramp, L // 2)
            win = np.ones(L)
            if r > 0:
                edge = 0.5 * (1.0 - np.cos(np.pi * (np.arange(r) + 1) / (r + 1)))
                win[:r] = edge
                win[L - r:] = edge[::-1]
            env[s:s + L] = np.maximum(env[s:s + L], win)
            bursts.append((int(s), int(s + L)))
        return env, bursts

    def _apply(self, x: Array, fs: int) -> Array:
        T = x.shape[0]
        if T < self.MIN_SAMPLES:
            raise ValueError(f"EMGBurst needs at least {self.MIN_SAMPLES} samples "
                             f"(sosfiltfilt padlen), got T={T}")
        env, bursts = self.gate(T, fs)
        self.last_bursts = bursts
        white = self.rng.standard_normal((T, N_LEADS))
        hi = min(self.BAND_HZ[1], 0.45 * fs)
        sos = sps.butter(self.FILTER_ORDER, [self.BAND_HZ[0], hi],
                         btype="bandpass", fs=fs, output="sos")
        noise = sps.sosfiltfilt(sos, white, axis=0)
        gated = noise * env[:, None]
        inside = env > 0
        p_gated = float(np.mean(gated[inside] ** 2))
        p_target = signal_power(x) / (10.0 ** (self.SNR_DB[self.severity] / 10.0))
        scale = math.sqrt(p_target / p_gated) if p_gated > 0 else 0.0
        return x + scale * gated


# --------------------------------------------------------------------------
# 5. calibration scale
# --------------------------------------------------------------------------


class CalibrationScale(Corruption):
    """Gain error ``y = s x`` with ``s = 1 + a u``, ``u ~ U[-1, 1]``, ``a`` =
    0.1 / 0.2 / 0.3 by tier. Tier 3 applies an independent ``s`` per lead by
    default (``per_lead=None`` means ``severity == 3``), modelling
    per-electrode gain mismatch; tiers 1-2 use one global gain, the pure
    calibration-constant error. A [12] vector ``u`` is always drawn and tiers
    1-2 broadcast ``u[0]``, so the draw order is tier-independent and tiers
    are nested realisations of one ``u``. ``last_scale`` is the [12] gain
    vector actually applied.
    """

    name = "calibration"
    HALF_RANGE: Dict[int, float] = {1: 0.1, 2: 0.2, 3: 0.3}

    def __init__(self, severity: int, rng: np.random.Generator,
                 per_lead: bool | None = None):
        super().__init__(severity, rng)
        self.per_lead = (severity == 3) if per_lead is None else bool(per_lead)

    @classmethod
    def parameters(cls, severity: int) -> Dict[str, object]:
        a = cls.HALF_RANGE[severity]
        return {"scale_range": (1.0 - a, 1.0 + a), "per_lead": severity == 3}

    def _apply(self, x: Array, fs: int) -> Array:
        a = self.HALF_RANGE[self.severity]
        u = self.rng.uniform(-1.0, 1.0, size=N_LEADS)
        s = 1.0 + a * u if self.per_lead else np.full(N_LEADS, 1.0 + a * u[0])
        self.last_scale = s
        return x * s[None, :]


# --------------------------------------------------------------------------
# 6. lead dropout
# --------------------------------------------------------------------------


class LeadDropout(Corruption):
    """Zero ``k`` leads chosen uniformly without replacement, ``k`` = tier:
    one permutation of the 12 leads is drawn and its first ``k`` entries are
    zeroed, so tier sets are nested for a fixed seed. Leads are treated as
    independent channels (see ``LEAD_NAMES``); no special-casing of the
    limb-lead dependency. ``last_dropped`` holds the zeroed lead indices.
    """

    name = "lead_dropout"
    N_DROPPED: Dict[int, int] = {1: 1, 2: 2, 3: 3}

    @classmethod
    def parameters(cls, severity: int) -> Dict[str, object]:
        return {"n_dropped": cls.N_DROPPED[severity]}

    def _apply(self, x: Array, fs: int) -> Array:
        k = self.N_DROPPED[self.severity]
        dropped = np.sort(self.rng.permutation(N_LEADS)[:k])
        self.last_dropped = dropped
        y = x.copy()
        y[:, dropped] = 0.0
        return y


# --------------------------------------------------------------------------
# suite
# --------------------------------------------------------------------------


CORRUPTIONS: Dict[str, Type[Corruption]] = {
    ResampleRoundTrip.name: ResampleRoundTrip,
    Powerline50.name: Powerline50,
    Powerline60.name: Powerline60,
    BaselineWander.name: BaselineWander,
    EMGBurst.name: EMGBurst,
    CalibrationScale.name: CalibrationScale,
    LeadDropout.name: LeadDropout,
}

# Corruptions whose tiers are increasing noise levels (used by the monotonicity
# test and by any robustness-curve plot that wants an ordered x-axis).
NOISE_CORRUPTIONS: Tuple[str, ...] = (Powerline50.name, Powerline60.name,
                                      BaselineWander.name, EMGBurst.name)


def eval_set_name(name: str, tier: int) -> str:
    """Registry ``eval_set`` for one cell, per ARCHITECTURE.md: ``P1_<name>_s<tier>``."""
    return f"P1_{name}_s{tier}"


def apply_suite(x: Array, fs: int, rng: np.random.Generator,
                names: Sequence[str] | None = None,
                tiers: Sequence[int] = TIERS) -> Dict[Tuple[str, int], Result]:
    """Corrupt one record under every (corruption, tier) cell.

    One child generator is spawned per *corruption* from ``rng`` (seeded by
    draws taken in fixed dict order), and the same child seed is reused for
    each tier of that corruption, so tiers are nested realisations of one
    draw. Passing ``make_rng(record_seed_from_id(record))`` makes the whole
    suite a pure function of the record id. Returns ``{(name, tier): (y, fs)}``.
    """
    names = list(CORRUPTIONS) if names is None else list(names)
    unknown = [n for n in names if n not in CORRUPTIONS]
    if unknown:
        raise KeyError(f"unknown corruptions {unknown}; known: {list(CORRUPTIONS)}")
    out: Dict[Tuple[str, int], Result] = {}
    for name in names:
        child_seed = int(rng.integers(0, 2 ** 63 - 1))
        for tier in tiers:
            corr = CORRUPTIONS[name](tier, np.random.default_rng(child_seed))
            out[(name, tier)] = corr(x, fs)
    return out


def describe_suite() -> Dict[str, Dict[int, Dict[str, object]]]:
    """``{name: {tier: parameters}}`` -- the numbers the paper cites."""
    return {name: {t: cls.parameters(t) for t in TIERS}
            for name, cls in CORRUPTIONS.items()}


__all__ = [
    "TIERS", "N_LEADS", "LEAD_NAMES", "SUITE_SEED", "SNR_DEFINED_AT", "CORRUPTIONS",
    "NOISE_CORRUPTIONS", "Corruption", "ResampleRoundTrip", "Powerline",
    "Powerline50", "Powerline60", "BaselineWander", "EMGBurst",
    "CalibrationScale", "LeadDropout", "apply_suite", "describe_suite",
    "eval_set_name", "make_rng", "record_seed_from_id", "signal_power", "snr_db",
]
