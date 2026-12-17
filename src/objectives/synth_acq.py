"""Synthesised acquisition variation at 250 Hz -- the factor S4.2 aligns against.

What
----
A training-time transformation family on the cached, preprocessed signals
``x [B, 12, 2250]`` (float32, 250 Hz, per-lead standardised, symmetric
zero-padded -- exactly what ``src/objectives/data.py`` yields). Every record
in a batch is assigned a class id ``0..K-1`` (``0`` = identity) drawn
*independently of everything else* and a severity ``s ~ U[0, 1]``; the
transformation is applied on the batch's device in torch, and the result is
re-standardised per lead so the encoder's input distribution is the anchor's.
``SynthAcq.__call__(x) -> (x_aug, ids)``; ``ids`` is the adversary's target.

Why
---
project constraint 3: every *observed* acquisition variable (cohort, rate,
duration) is label-informative in the training corpora, so an adversary on
any of them removes label signal. The variation this module produces is
assigned by a coin flip, so by construction it carries no information about
cohort or class; an encoder made invariant to it loses nothing it needs for
the label. That is the S4.2 contribution (PLAN.md), and the two arms that
adversarially remove *observed* provenance are its negative controls.

Correspondence with P1 (``src/compass/p1_corruptions.py``)
----------------------------------------------------------
P1 is defined on raw signals at the native rate (400/500 Hz, mV) *before*
the anchor's preprocessing, and what reaches the encoder is P1 followed by
``team.data.team_process``: ``nk.ecg_clean`` (a zero-phase 5th-order
Butterworth high-pass at 0.5 Hz, then a 5-sample moving average -- the
"powerline" filter, a null at exactly 50 Hz and a low-pass above ~35 Hz at
250 Hz) and the per-lead z-score. That cleaning is linear, so for an additive
perturbation ``n``: ``clean(x_raw + n) = clean(x_raw) + clean(n) = x + clean(n)``.
This family therefore generates P1's perturbation on the preprocessed signal
and passes it through :class:`AnchorCleaning` -- the *exact* ``nk.ecg_clean``
operator at 250 Hz as a dense zero-phase matrix (built once per support
length with the same scipy calls, cached on the device; one [B*12, n] x
[n, n] matmul per support layout, ~9 ms per batch of 100 on an RTX A6000)
-- before re-standardising. Measured on
SaMi-Trop records (``tests/test_s42.py::test_family_matches_p1_after_anchor_cleaning``),
this puts every class within a small factor of the relative energy the P1
cell actually delivers to the encoder, where the uncleaned family was ~30-90x
too strong for baseline wander and EMG and injected a mains tone the
anchor's moving average removes entirely (what survives P1 mains is the
high-pass filter's edge transient, which the operator reproduces).

=====================  ====================  =====================================
this class             P1 corruption         difference from "P1 then anchor cleaning"
=====================  ====================  =====================================
baseline_wander        BaselineWander        none: 1-3 sinusoids in 0.05-0.5 Hz,
                                             amplitude 0.1 -> 0.6 x lead std
                                             (tiers 1 -> 3), per-lead jitter 10%;
                                             then the cleaning operator
emg_burst              EMGBurst              band 20-120 Hz instead of 20-150 Hz
                                             (150 > Nyquist); brick-wall FFT
                                             band-limit instead of a 4th-order
                                             zero-phase Butterworth; 1-3 bursts
                                             of 0.3-1.5 s, in-burst SNR 25 -> 12 dB
                                             against the *preprocessed* record
                                             power (P1: raw power); then the
                                             cleaning operator
powerline_50 / _60     Powerline50 / 60      fundamental only: P1's 3rd harmonics
                                             (150 / 180 Hz) exceed Nyquist and
                                             the anchor's own Fourier resampling
                                             to 250 Hz discards them; the 2nd
                                             harmonics would survive resampling
                                             but are dropped; SNR 30 -> 15 dB
                                             against preprocessed power; then
                                             the cleaning operator, which nulls
                                             the tone and leaves the high-pass
                                             edge transient P1 leaves
calibration_scale      CalibrationScale      gain 1 + a u, a = 0.1 -> 0.3, global
                                             for s <= 2/3 and per-lead above
                                             (P1 tier 3). NOT re-standardised
                                             and NOT cleaned: the anchor's
                                             per-lead z-score absorbs a static
                                             gain exactly, so P1's cell is a
                                             null post-preprocessing (measured
                                             0); keeping the gain is the only
                                             way the class exists on the
                                             preprocessed signal. The one class
                                             the encoder never meets at test time
lead_dropout           LeadDropout           none: k = 1 -> 3 leads zeroed; the
                                             cleaning of a zero lead is zero
bandwidth_reduction    (none)                brick-wall low-pass at {30, 25, 20}
                                             Hz (tiers 1 -> 3), the monitor /
                                             ambulatory-device bandwidth. P1's
                                             ResampleRoundTrip has no
                                             post-preprocessing analogue: its
                                             intermediate Nyquist (>= 125 Hz)
                                             lies above everything the anchor's
                                             moving average leaves (preprocessed
                                             records hold < 1e-4 of their energy
                                             above 40 Hz, measured), so P1's cell
                                             delivers ~0 to the encoder and a
                                             {150, 125, 100} Hz decimation was a
                                             near no-op (1e-5 relative energy).
                                             The cut-offs sit inside the surviving
                                             band so each tier is a real change
                                             (~1e-3 / 5e-3 / 3e-2 relative energy
                                             on SaMi-Trop)
=====================  ====================  =====================================

Severity ``s`` is continuous; ``tier_of(s)`` maps it onto P1's three tiers
(``s = 0, 0.5, 1`` reproduce tiers 1, 2, 3 of the continuous parameters, the
discrete ones split ``[0, 1]`` in thirds). SNR is defined as in P1 -- against
the per-record AC power over all leads -- but on the preprocessed signal
*before* the cleaning operator, so it is P1's nominal (pre-cleaning) SNR
measured against the cleaned record power rather than the raw one.

The cleaning operator is exact for records that were not trimmed (the 7.3 s
CODE-15% / SaMi-Trop layout, cleaned at their own length and then padded).
Records longer than 9 s were cleaned at full length and *then* cut to 2250
samples; their perturbation is cleaned as a 2250-sample record, so the
right-edge transient that the trim would have discarded is kept. That is the
one approximation.

Padding
-------
The anchor standardises the resampled record and *then* zero-pads it to 2250
samples, so a 7.3 s record carries ~420 exact zeros at each end. Every
transformation here is confined to the record's support (the span between
the first and last non-zero sample across leads) and the padding is restored
to exact zeros, so the augmentation cannot leak duration -- which is
label-informative (constraint 3) -- through noise in the padded region.

Re-standardisation
------------------
For every class except ``calibration_scale`` the output lead is mapped
affinely so its mean and standard deviation *over the support* equal the
input lead's. This is the anchor's per-lead z-score applied to the augmented
signal, expressed relative to the input so that a padded record keeps its
anchor statistics (std ~0.90 over the full window) rather than being
re-scaled to 1. A lead with zero variance (dropped) is left at zero.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Sequence

import numpy as np
import scipy.signal as sps
import torch

FS = 250
SEQ_LEN = 2250
N_LEADS = 12

#: Class ids in order; ``0`` is the identity.
CLASSES: tuple[str, ...] = (
    "identity",
    "baseline_wander",
    "emg_burst",
    "powerline_50",
    "powerline_60",
    "calibration_scale",
    "lead_dropout",
    "bandwidth_reduction",
)
N_CLASSES = len(CLASSES)
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

#: Which P1 corruption each class stands in for (paper table; see module docstring).
P1_CORRESPONDENCE: dict[str, str | None] = {
    "identity": None,
    "baseline_wander": "baseline_wander",
    "emg_burst": "emg_burst",
    "powerline_50": "powerline_50",
    "powerline_60": "powerline_60",
    "calibration_scale": "calibration",
    "lead_dropout": "lead_dropout",
    "bandwidth_reduction": None,  # P1's resample cell has no post-preprocessing analogue (docstring)
}

#: Classes whose output is NOT re-standardised (the gain is the perturbation).
KEEP_SCALE: frozenset[str] = frozenset({"calibration_scale"})

#: Additive classes whose perturbation goes through :class:`AnchorCleaning`
#: (P1 corrupts before the anchor cleans; the cleaning is linear).
CLEANED: frozenset[str] = frozenset({"baseline_wander", "emg_burst", "powerline_50", "powerline_60"})

#: ``nk.ecg_clean`` at 250 Hz, as ``team.data.team_process`` calls it
#: (``neurokit2.ecg.ecg_clean._ecg_clean_nk``): Butterworth high-pass order 5
#: at 0.5 Hz via ``sosfiltfilt``, then ``filtfilt(ones(fs // 50), [fs // 50])``.
CLEAN_HP_HZ = 0.5
CLEAN_HP_ORDER = 5
CLEAN_POWERLINE_HZ = 50
#: Supports shorter than this cannot be filtered (``sosfiltfilt`` pad length);
#: their perturbation is left uncleaned. No real record is this short.
MIN_CLEAN_LEN = 32

# Parameter ranges, tier 1 -> tier 3 of P1 (continuous in severity).
BASELINE_AMP_REL_STD = (0.1, 0.6)  # x lead std
BASELINE_FREQ_HZ = (0.05, 0.5)
BASELINE_N_SINUSOIDS = (1, 3)
BASELINE_JITTER = 0.1
EMG_BAND_HZ = (20.0, 120.0)
EMG_SNR_DB = (25.0, 12.0)
EMG_N_BURSTS = (1, 3)
EMG_BURST_S = (0.3, 1.5)
EMG_RAMP_S = 0.02
POWERLINE_SNR_DB = (30.0, 15.0)
CALIBRATION_HALF_RANGE = (0.1, 0.3)
CALIBRATION_PER_LEAD_ABOVE = 2.0 / 3.0
LEAD_DROPOUT_K = (1, 3)
BANDWIDTH_CUTOFF_HZ = (30.0, 25.0, 20.0)  # tier 1, 2, 3: monitor-bandwidth low-pass

EPS = 1e-6


def tier_of(severity: torch.Tensor) -> torch.Tensor:
    """P1 tier (1..3) of a continuous severity in ``[0, 1]``: thirds."""
    return (severity * 3).floor().clamp(0, 2).long() + 1


def _lerp(lo: float, hi: float, s: torch.Tensor) -> torch.Tensor:
    return lo + (hi - lo) * s


# --------------------------------------------------------------------------
# Support and statistics
# --------------------------------------------------------------------------


def support_mask(x: torch.Tensor) -> torch.Tensor:
    """Bool ``[B, 1, T]``: the span between the first and last non-zero sample
    of any lead (the anchor's symmetric zero-padding lies outside it). An
    all-zero record gets a full support so downstream statistics stay finite."""
    b, _, t = x.shape
    nz = (x != 0).any(dim=1)  # [B, T]
    idx = torch.arange(t, device=x.device)
    first = torch.where(nz, idx, torch.full_like(idx, t)).amin(dim=1)  # [B]
    last = torch.where(nz, idx, torch.full_like(idx, -1)).amax(dim=1)
    empty = last < first
    first = torch.where(empty, torch.zeros_like(first), first)
    last = torch.where(empty, torch.full_like(last, t - 1), last)
    m = (idx[None, :] >= first[:, None]) & (idx[None, :] <= last[:, None])
    return m[:, None, :]


def lead_moments(x: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-lead mean and std over the support: two ``[B, 12]`` tensors."""
    mf = m.to(x.dtype)
    n = mf.sum(dim=-1).clamp_min(1.0)  # [B, 1]
    mean = (x * mf).sum(dim=-1) / n
    var = (((x - mean[..., None]) * mf) ** 2).sum(dim=-1) / n
    return mean, var.clamp_min(0.0).sqrt()


def signal_power(x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """P1's ``signal_power`` per record: mean square over leads and support
    samples after removing each lead's mean. ``[B]``."""
    mean, _ = lead_moments(x, m)
    mf = m.to(x.dtype)
    ac = (x - mean[..., None]) * mf
    return (ac ** 2).sum(dim=(1, 2)) / (mf.sum(dim=(1, 2)) * x.shape[1]).clamp_min(1.0)


def restandardise_like(y: torch.Tensor, x: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Map every lead of ``y`` affinely so its support mean/std equal ``x``'s;
    leads of ``y`` with (near) zero variance are left untouched; the padding
    is restored to exact zeros."""
    mx, sx = lead_moments(x, m)
    my, sy = lead_moments(y, m)
    ok = sy > EPS
    scale = torch.where(ok, sx / sy.clamp_min(EPS), torch.ones_like(sy))
    shift = torch.where(ok, mx - my * scale, torch.zeros_like(my))
    out = y * scale[..., None] + shift[..., None]
    return out * m.to(out.dtype)


# --------------------------------------------------------------------------
# Transformations: each maps (x [b,12,T], severity [b], m [b,1,T], gen) -> y
# --------------------------------------------------------------------------


def _u(shape, gen: torch.Generator | None, device, lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
    return torch.rand(shape, generator=gen, device=device) * (hi - lo) + lo


def _rfftfreq(t: int, device) -> torch.Tensor:
    return torch.fft.rfftfreq(t, d=1.0 / FS, device=device)


def baseline_wander(x, sev, m, gen):
    b, c, t = x.shape
    dev = x.device
    n_sin = torch.randint(BASELINE_N_SINUSOIDS[0], BASELINE_N_SINUSOIDS[1] + 1, (b,), generator=gen, device=dev)
    k = BASELINE_N_SINUSOIDS[1]
    f = _u((b, k), gen, dev, *BASELINE_FREQ_HZ)
    ph = _u((b, k), gen, dev, 0.0, 2 * math.pi)
    active = (torch.arange(k, device=dev)[None, :] < n_sin[:, None]).to(x.dtype)
    tt = torch.arange(t, device=dev, dtype=x.dtype) / FS
    w = (active[:, :, None] * torch.sin(2 * math.pi * f[:, :, None] * tt[None, None, :] + ph[:, :, None])).sum(1)
    w = w / w.abs().amax(dim=1, keepdim=True).clamp_min(EPS)  # unit peak, [b, T]
    _, sx = lead_moments(x, m)
    jitter = _u((b, c), gen, dev, 1.0 - BASELINE_JITTER, 1.0 + BASELINE_JITTER)
    amp = _lerp(*BASELINE_AMP_REL_STD, sev)[:, None] * sx * jitter  # [b, 12]
    return x + w[:, None, :] * amp[:, :, None]


def _burst_envelope(b, t, m, gen, device, dtype):
    """Union of 1-3 raised-edge bursts of 0.3-1.5 s placed inside the support. ``[b, T]``."""
    n_b = torch.randint(EMG_N_BURSTS[0], EMG_N_BURSTS[1] + 1, (b,), generator=gen, device=device)
    k = EMG_N_BURSTS[1]
    idx = torch.arange(t, device=device)
    first = torch.where(m[:, 0, :], idx[None, :], torch.full((1, t), t, device=device)).amin(1)  # [b]
    last = torch.where(m[:, 0, :], idx[None, :], torch.full((1, t), -1, device=device)).amax(1)
    n_sup = (last - first + 1).clamp_min(2)
    length = (_u((b, k), gen, device, *EMG_BURST_S) * FS).round().long()
    length = torch.minimum(length.clamp_min(2), n_sup[:, None])
    start = first[:, None] + (_u((b, k), gen, device) * (n_sup[:, None] - length + 1).to(dtype)).floor().long()
    ramp = max(1, int(round(EMG_RAMP_S * FS)))
    r = torch.minimum(torch.full_like(length, ramp), length // 2).clamp_min(1).to(dtype)
    tt = idx[None, None, :].to(dtype)
    a = (tt - start[:, :, None].to(dtype) + 1.0) / r[:, :, None]
    bb = (start[:, :, None].to(dtype) + length[:, :, None].to(dtype) - tt) / r[:, :, None]
    win = torch.minimum(a, bb).clamp(0.0, 1.0)
    active = (torch.arange(k, device=device)[None, :] < n_b[:, None]).to(dtype)
    env = (win * active[:, :, None]).amax(dim=1)  # [b, T]
    return env * m[:, 0, :].to(dtype)


def emg_burst(x, sev, m, gen):
    b, c, t = x.shape
    dev = x.device
    white = torch.randn((b, c, t), generator=gen, device=dev, dtype=x.dtype)
    freqs = _rfftfreq(t, dev)
    band = ((freqs >= EMG_BAND_HZ[0]) & (freqs <= EMG_BAND_HZ[1])).to(torch.complex64 if x.dtype == torch.float32 else torch.complex128)
    noise = torch.fft.irfft(torch.fft.rfft(white, dim=-1) * band, n=t, dim=-1)
    env = _burst_envelope(b, t, m, gen, dev, x.dtype)
    gated = noise * env[:, None, :]
    inside = (env > 0).to(x.dtype)
    p_gated = (gated ** 2 * inside[:, None, :]).sum(dim=(1, 2)) / (inside.sum(1) * c).clamp_min(1.0)
    snr = _lerp(*EMG_SNR_DB, sev)
    p_target = signal_power(x, m) / (10.0 ** (snr / 10.0))
    scale = torch.where(p_gated > 0, (p_target / p_gated.clamp_min(EPS)).sqrt(), torch.zeros_like(p_gated))
    return x + scale[:, None, None] * gated


def _powerline(x, sev, m, gen, f0: float):
    b, c, t = x.shape
    dev = x.device
    phase = _u((b,), gen, dev, 0.0, 2 * math.pi)
    tt = torch.arange(t, device=dev, dtype=x.dtype) / FS
    tone = torch.sin(2 * math.pi * f0 * tt[None, :] + phase[:, None])  # [b, T]
    snr = _lerp(*POWERLINE_SNR_DB, sev)
    p_noise = signal_power(x, m) / (10.0 ** (snr / 10.0))
    amp = (p_noise / 0.5).sqrt()  # unit sine has power 1/2
    return x + amp[:, None, None] * tone[:, None, :]


def powerline_50(x, sev, m, gen):
    return _powerline(x, sev, m, gen, 50.0)


def powerline_60(x, sev, m, gen):
    return _powerline(x, sev, m, gen, 60.0)


def calibration_scale(x, sev, m, gen):
    b, c, _ = x.shape
    a = _lerp(*CALIBRATION_HALF_RANGE, sev)[:, None]  # [b, 1]
    u = _u((b, c), gen, x.device, -1.0, 1.0)
    per_lead = (sev > CALIBRATION_PER_LEAD_ABOVE)[:, None]
    s = 1.0 + a * torch.where(per_lead, u, u[:, :1].expand(-1, c))
    return x * s[:, :, None]


def lead_dropout(x, sev, m, gen):
    b, c, _ = x.shape
    k = (LEAD_DROPOUT_K[0] + (sev * (LEAD_DROPOUT_K[1] - LEAD_DROPOUT_K[0] + 1)).floor()).clamp(
        LEAD_DROPOUT_K[0], LEAD_DROPOUT_K[1]
    ).long()
    rank = torch.argsort(torch.argsort(torch.rand((b, c), generator=gen, device=x.device), dim=1), dim=1)
    keep = (rank >= k[:, None]).to(x.dtype)
    return x * keep[:, :, None]


def bandwidth_reduction(x, sev, m, gen):
    """Brick-wall low-pass at the tier's cut-off (inside the band the anchor's
    cleaning leaves; see the module docstring for why not a decimation)."""
    b, c, t = x.shape
    cutoffs = torch.tensor(BANDWIDTH_CUTOFF_HZ, device=x.device, dtype=x.dtype)
    cutoff = cutoffs[tier_of(sev) - 1]  # [b]
    freqs = _rfftfreq(t, x.device).to(x.dtype)
    keep = (freqs[None, :] <= cutoff[:, None])[:, None, :]  # [b, 1, F]
    spec = torch.fft.rfft(x, dim=-1)
    return torch.fft.irfft(spec * keep.to(spec.dtype), n=t, dim=-1)


# --------------------------------------------------------------------------
# The anchor's cleaning as a linear operator
# --------------------------------------------------------------------------


def anchor_clean_operator(n: int) -> np.ndarray:
    """``nk.ecg_clean(., sampling_rate=250)`` on a length-``n`` signal as a dense
    ``[n, n]`` float64 matrix ``L`` (``clean(v) = L @ v``), built by pushing the
    identity through the same scipy calls neurokit makes (asserted equal to
    ``nk.ecg_clean`` in ``tests/test_s42.py``). Both filters are zero-phase
    (forward-backward) with scipy's odd-extension padding, which is what makes
    the edge transient part of the operator."""
    if n < MIN_CLEAN_LEN:
        raise ValueError(f"need at least {MIN_CLEAN_LEN} samples to clean, got {n}")
    sos = sps.butter(CLEAN_HP_ORDER, CLEAN_HP_HZ, btype="highpass", fs=FS, output="sos")
    y = sps.sosfiltfilt(sos, np.eye(n), axis=0)
    b = np.ones(int(FS / CLEAN_POWERLINE_HZ))
    return np.ascontiguousarray(sps.filtfilt(b, [float(len(b))], y, axis=0, method="pad"))


def support_bounds(m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(first, length)`` of each record's support, long ``[B]`` each."""
    mm = m[:, 0, :]
    t = mm.shape[-1]
    idx = torch.arange(t, device=m.device)
    first = torch.where(mm, idx[None, :], torch.full((1, t), t, device=m.device)).amin(1)
    last = torch.where(mm, idx[None, :], torch.full((1, t), -1, device=m.device)).amax(1)
    return first, last - first + 1


class AnchorCleaning:
    """Apply :func:`anchor_clean_operator` to a batch of perturbations, each on
    its own support, with the operators cached per (length, device).

    ``__call__(d, m)``: ``d [B, 12, T]`` is an additive perturbation confined
    to the support ``m``; the result is ``clean(d)`` on the support and zero
    outside. Records are grouped by support so a batch costs one matmul per
    distinct layout (two in the training corpora). Runs in float32 whatever
    the autocast state: the surviving transient is a few percent of the
    perturbation and bf16 would not resolve it. At most ``max_cached``
    operators are kept (~20 MB each at 2250 samples); the oldest is evicted.
    """

    def __init__(self, max_cached: int = 8):
        self.max_cached = int(max_cached)
        self._ops: dict[tuple[int, str], torch.Tensor] = {}

    def operator(self, n: int, device: torch.device | str) -> torch.Tensor:
        key = (int(n), str(torch.device(device)))
        op = self._ops.get(key)
        if op is None:
            op = torch.from_numpy(anchor_clean_operator(int(n))).to(device=device, dtype=torch.float32)
            if len(self._ops) >= self.max_cached:
                del self._ops[next(iter(self._ops))]
            self._ops[key] = op
        return op

    def __call__(self, d: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        first, length = support_bounds(m)
        keys = torch.stack([first, length], 1).unique(dim=0).tolist()
        out = torch.zeros_like(d)
        with torch.autocast(device_type=d.device.type, enabled=False):
            for f, n in keys:
                rows = ((first == f) & (length == n)).nonzero(as_tuple=True)[0]
                seg = d[rows, :, f : f + n].float()
                if n < MIN_CLEAN_LEN:
                    out[rows, :, f : f + n] = seg.to(out.dtype)
                    continue
                out[rows, :, f : f + n] = (seg @ self.operator(n, d.device).T).to(out.dtype)
        return out


#: Shared operator cache for :func:`apply_transform` callers that pass ``clean=True``.
DEFAULT_CLEANING = AnchorCleaning()


TRANSFORMS = {
    "baseline_wander": baseline_wander,
    "emg_burst": emg_burst,
    "powerline_50": powerline_50,
    "powerline_60": powerline_60,
    "calibration_scale": calibration_scale,
    "lead_dropout": lead_dropout,
    "bandwidth_reduction": bandwidth_reduction,
}


def apply_transform(
    name: str,
    x: torch.Tensor,
    severity: torch.Tensor,
    gen: torch.Generator | None = None,
    restandardise: bool = True,
    clean: bool | AnchorCleaning = True,
) -> torch.Tensor:
    """Apply one named class to a whole batch ``x [b, 12, T]`` at ``severity [b]``.

    ``identity`` returns ``x`` unchanged. Every other class is confined to the
    support; the additive classes in :data:`CLEANED` have their perturbation
    passed through the anchor's cleaning operator (``clean``: True uses the
    shared cache, an :class:`AnchorCleaning` uses that one, False skips it --
    the pre-cleaning family, for tests and measurement); the result is
    re-standardised unless the class is in :data:`KEEP_SCALE` or
    ``restandardise`` is False.
    """
    if name == "identity":
        return x
    if name not in TRANSFORMS:
        raise KeyError(f"unknown transformation {name!r}; known: {CLASSES}")
    if x.ndim != 3 or x.shape[1] != N_LEADS:
        raise ValueError(f"expected [b, {N_LEADS}, T], got {tuple(x.shape)}")
    severity = severity.to(x.device, x.dtype).reshape(-1)
    if severity.shape[0] != x.shape[0]:
        raise ValueError("severity must have one entry per record")
    m = support_mask(x)
    y = TRANSFORMS[name](x, severity, m, gen)
    if name in CLEANED and clean is not False:
        cleaner = DEFAULT_CLEANING if clean is True else clean
        y = x + cleaner((y - x) * m.to(y.dtype), m)
    if restandardise and name not in KEEP_SCALE:
        y = restandardise_like(y, x, m)
    else:
        y = y * m.to(y.dtype)
    return y


# --------------------------------------------------------------------------
# The family
# --------------------------------------------------------------------------


class Draw(NamedTuple):
    ids: torch.Tensor  # long [B]
    severity: torch.Tensor  # float [B] in [0, 1]


class SynthAcq:
    """Per-record random member of the family, on the batch's device.

    ``aug_prob`` is the probability that a record is transformed at all;
    given that, the class is uniform over the non-identity members. The
    default ``(K-1)/K`` makes the draw uniform over *all* K classes, identity
    included, which is what the adversary's chance level ``1/K`` assumes.
    The generator lives on ``device`` so the draws never cross the bus.
    """

    def __init__(
        self,
        seed: int = 0,
        device: str | torch.device = "cpu",
        aug_prob: float = (N_CLASSES - 1) / N_CLASSES,
        classes: Sequence[str] = CLASSES,
        restandardise: bool = True,
    ):
        if not 0.0 <= aug_prob <= 1.0:
            raise ValueError(f"aug_prob must be in [0, 1], got {aug_prob}")
        if tuple(classes)[0] != "identity":
            raise ValueError("class 0 must be 'identity'")
        unknown = set(classes) - set(CLASSES)
        if unknown:
            raise KeyError(f"unknown classes {sorted(unknown)}")
        self.classes = tuple(classes)
        self.n_classes = len(self.classes)
        self.aug_prob = float(aug_prob)
        self.restandardise = bool(restandardise)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(self.seed)
        self.cleaning = AnchorCleaning()

    def draw(self, batch_size: int) -> Draw:
        """Class ids and severities for ``batch_size`` records, independent of the data."""
        aug = torch.rand((batch_size,), generator=self.gen, device=self.device) < self.aug_prob
        which = torch.randint(1, self.n_classes, (batch_size,), generator=self.gen, device=self.device)
        ids = torch.where(aug, which, torch.zeros_like(which))
        sev = torch.rand((batch_size,), generator=self.gen, device=self.device)
        return Draw(ids, sev)

    def transform(self, x: torch.Tensor, ids: torch.Tensor, severity: torch.Tensor) -> torch.Tensor:
        """Apply the drawn classes to ``x [B, 12, T]``; identity rows are returned bit-exact.

        Every class is computed on the *full* batch and the rows are selected
        with ``torch.where``: seven elementwise passes plus two FFT pairs on a
        fixed shape cost ~20 ms on a GPU, whereas gathering each class's rows
        into a sub-batch of a different size every step made cuFFT re-plan
        each call (~0.5 s per batch, measured). It also fixes the RNG
        consumption per call, so a seed reproduces the augmentation exactly
        regardless of which ids were drawn. The :data:`CLEANED` classes'
        perturbations are merged by id and cleaned in one pass (one matmul
        per support layout instead of four); row for row the result equals
        :func:`apply_transform` on that class.
        """
        if x.device.type != self.device.type or (
            self.device.index is not None and x.device.index is not None and x.device.index != self.device.index
        ):
            raise ValueError(f"x is on {x.device}, SynthAcq on {self.device}")
        m = support_mask(x)
        y = x
        d_add = torch.zeros_like(x)
        any_cleaned = torch.zeros_like(ids, dtype=torch.bool)
        for cid in range(1, self.n_classes):
            name = self.classes[cid]
            sel = (ids == cid)[:, None, None]
            if name in CLEANED:
                d = (TRANSFORMS[name](x, severity, m, self.gen) - x) * m.to(x.dtype)
                d_add = torch.where(sel, d, d_add)
                any_cleaned |= ids == cid
            else:
                yc = apply_transform(name, x, severity, self.gen, self.restandardise, clean=False)
                y = torch.where(sel, yc, y)
        if bool(any_cleaned.any()):
            yc = x + self.cleaning(d_add, m)
            yc = restandardise_like(yc, x, m) if self.restandardise else yc * m.to(yc.dtype)
            y = torch.where(any_cleaned[:, None, None], yc, y)
        return y

    def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(x_aug, ids)`` -- the augmented batch and the adversary's targets."""
        d = self.draw(x.shape[0])
        self.last_draw = d
        return self.transform(x, d.ids, d.severity), d.ids


def describe_family() -> dict[str, dict]:
    """The parameters the paper cites, one entry per class.

    ``defined_on`` says where the family lives: on the anchor-preprocessed
    signal, with the additive classes passed through the anchor's own cleaning
    so that each is "P1's perturbation as the encoder receives it". ``p1`` is
    the P1 cell a class stands in for (None: no post-preprocessing analogue)
    and ``cleaned`` whether the perturbation went through the operator.
    """
    common = {
        "fs": FS,
        "defined_on": "anchor-preprocessed signal at 250 Hz (after nk.ecg_clean and the per-lead z-score)",
        "cleaning": (f"nk.ecg_clean at {FS} Hz as an exact linear operator (Butterworth high-pass order "
                     f"{CLEAN_HP_ORDER} at {CLEAN_HP_HZ} Hz + {int(FS / CLEAN_POWERLINE_HZ)}-sample moving average, "
                     "both zero-phase) applied to the additive perturbation, since clean(x + n) = x + clean(n)"),
        "severity": "U[0,1]; tier_of(s) = 1 + floor(3 s)",
        "restandardise": "per lead to the input lead's support mean/std",
        "support": "between first and last non-zero sample; padding kept at 0",
        "approximation": "records trimmed to 9 s were cleaned at full length; their perturbation is cleaned at 2250 samples",
    }
    return {
        "identity": {"p1": None, "cleaned": False},
        "baseline_wander": {"p1": "baseline_wander", "cleaned": True, "amp_rel_std": BASELINE_AMP_REL_STD,
                            "freq_hz": BASELINE_FREQ_HZ, "n_sinusoids": BASELINE_N_SINUSOIDS,
                            "jitter": BASELINE_JITTER},
        "emg_burst": {"p1": "emg_burst", "cleaned": True, "band_hz": EMG_BAND_HZ, "snr_db_in_burst": EMG_SNR_DB,
                      "n_bursts": EMG_N_BURSTS, "burst_s": EMG_BURST_S, "filter": "brick-wall FFT",
                      "snr_against": "preprocessed record power, before cleaning"},
        "powerline_50": {"p1": "powerline_50", "cleaned": True, "f0_hz": 50, "snr_db": POWERLINE_SNR_DB,
                         "harmonics": "fundamental only",
                         "note": "the moving average nulls 50 Hz; what survives is the high-pass edge transient, as under P1"},
        "powerline_60": {"p1": "powerline_60", "cleaned": True, "f0_hz": 60, "snr_db": POWERLINE_SNR_DB,
                         "harmonics": "fundamental only",
                         "note": "the moving average leaves 3% of the tone amplitude plus the high-pass edge transient, as under P1"},
        "calibration_scale": {"p1": "calibration", "cleaned": False, "half_range": CALIBRATION_HALF_RANGE,
                              "per_lead_above_severity": CALIBRATION_PER_LEAD_ABOVE, "restandardised": False,
                              "note": "P1's cell is null after the per-lead z-score; the gain is kept so the class exists"},
        "lead_dropout": {"p1": "lead_dropout", "cleaned": False, "n_dropped": LEAD_DROPOUT_K},
        "bandwidth_reduction": {"p1": None, "cleaned": False, "cutoff_hz": BANDWIDTH_CUTOFF_HZ,
                                "method": "brick-wall FFT low-pass",
                                "note": "P1's resample cell delivers ~0 after cleaning; monitor-bandwidth low-pass instead"},
        "_common": common,
    }


__all__ = [
    "FS", "SEQ_LEN", "N_LEADS", "CLASSES", "N_CLASSES", "CLASS_ID", "P1_CORRESPONDENCE", "KEEP_SCALE",
    "CLEANED", "SynthAcq", "Draw", "apply_transform", "support_mask", "support_bounds", "lead_moments",
    "signal_power", "restandardise_like", "tier_of", "describe_family", "TRANSFORMS",
    "AnchorCleaning", "anchor_clean_operator", "DEFAULT_CLEANING", "BANDWIDTH_CUTOFF_HZ",
]
