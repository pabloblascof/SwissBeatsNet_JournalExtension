"""S4X variational arms (DECISIONS.md D-033, ``docs/journal/S4X_DESIGN.md``, research note R2).

Two plugin classes for the continued-pretraining runner (``src/objectives/plugins.py``):

``SharedPrivateMMVM`` -- arm ``vshare`` (R2 design B, "shared + lead-private MAE", with design A's
    exact MMVM mixture prior on the shared block);
``IndependentLeadVAE`` -- arm ``vind``, R2's mandatory control: the same stochastic per-lead
    latents, heads and decoders with independent ``N(0, I)`` priors (MMVM's "independent" /
    "unimodal" baseline, i.e. the mixture prior at ``alpha = 1``).

What
----
Both arms keep the anchor's masked reconstruction ``L_MAE`` (mask 0.9, ``anchor_masked_forward``)
unchanged and add one auxiliary variational term (R2 section 3):

* **posterior pass** (R2 3.2): a second, less-masked encoder pass
  ``encode_per_lead_tokens(encoder, x, rho_post)``; ``c_l`` is lead ``l``'s token 0 (the left SEP,
  "CLS" -- the token the downstream head reads), so the auxiliary objective shapes the head's input;
* **posterior head** (R2 3.2): ``MLP([LN(c_l); E_lead[l]])`` with a learned lead embedding (the
  per-lead encoder has none) -> diagonal Gaussians ``q(s_l | x_l)`` (shared block, ``d_shared``) and
  ``q(w_l | x_l)`` (lead-private block, ``d_private``), log-variances kept inside ``[-8, 4]``;
* **decoders** (R2 3.3-3.4, design rules R1/R2): two small MLPs that see only a latent and the lead
  identity ``E_dec[l]`` -- never the visible patch tokens -- ``D_s([s_l; E_dec[l]])`` from the shared
  block alone and ``D_f([sg(s_l); w_l; E_dec[l]])`` from shared + private (stop-gradient on ``s`` in
  the full path, MMVAE++ / R2 4.B, so ``s`` is shaped only by its own decoder and its prior);
* **target** (R2 3.3): the lead's 12-lead-synchronous **median beat**, ``beat_pre + beat_post`` = 200
  samples (-248 .. +552 ms at 250 Hz) around a QRS fiducial common to all leads, computed on the
  device from the batch itself by :func:`median_beats` (no cache, no row lookup: the same function
  serves ``step`` and ``diagnostics``, which receives no rows). It is built from the anchor's cached
  input, so it is in per-lead z-units (R2 wanted raw amplitude; the S4X data contract is
  ``signals_250hz.f32``). Windows never touch the zero padding of 7.3 s records, so the duration cue
  (D-035) is absent from the target. Records without >= 3 clean beats (beat-to-median correlation
  < ``beat_min_quality``) drop out of the auxiliary loss only (R2 3.3 ``valid_b``);
* **priors**: ``w_l ~ N(0, I)`` in both arms, with free bits per lead (R2 4.B). ``s_l``:

  - ``vshare``: MMVM's data-dependent mixture ``h(s | X) = alpha N(0, I) + (1 - alpha) (1/12)
    sum_m q(s | x_m)`` (own posterior included, Sutter et al. 2024), with the **exact** KL
    estimated by Monte Carlo (:func:`mmvm_kl_exact`, R2 3.5; every draw is <= log(12 / (1 - alpha)))
    -- not the Jensen pairwise bound the official code optimises (:func:`mmvm_kl_jensen_bound`,
    kept for tests) -- and ``alpha`` annealed linearly 1 -> ``alpha_final`` over the first
    ``alpha_anneal`` of training (R2 3.5; MMVM's ``init_alpha_value`` / ``final_alpha_value``);
  - ``vind``: ``N(0, I)`` (closed form).

Loss, per record, leads averaged, over the batch's valid records::

    L = L_MAE + lambda_lat * [ (MSE_s + MSE_f) / sigma_x**2
                               + warm(p) * ( beta_shared * KL_s + beta_private * mean_l max(KL_w,l, free_bits) ) ]

``MSE`` is per sample, ``KL`` in nats per lead; ``beta = 2 / T_b`` is the proper Gaussian ELBO at
``sigma_x`` (so ``sigma_x`` sets the rate); ``warm`` is a linear KL warm-up over the first ``kl_warmup``
of training (Bowman et al. 2016) and the free bits are per lead on the batch-mean KL (Kingma et al.
2016), both R2's collapse controls. KLs, decoders and losses run in float32 outside the runner's
bf16 autocast. Every setting is a constructor keyword, i.e. ``plugin_kwargs`` in the YAML, and so
enters ``config_sha``.

Why the arms differ in the prior alone
--------------------------------------
R2's design B couples leads by cross-reconstruction (MMVAE+). Here, as in MMVM itself, the only
cross-lead coupling of ``vshare`` is its prior: ``vind`` -- R2 section 6's "same scaffold with an
N(0, I) prior and no cross-lead coupling" -- is then exactly ``vshare`` at ``alpha = 1``, with the same
parameters (names and shapes) and the same losses, so ``vshare - vind`` isolates the multi-view
structure from the effect of merely giving the CLS a summarisation job (R2 section 6). Note the exact
mixture KL is bounded (``<= log 12`` nats per lead at ``alpha = 0``), so the shared block's rate is
capped in ``vshare`` and not in ``vind``: that is MMVM's "soft sharing" (R2 1.2), not a bug.

Monitoring (``train_log.jsonl`` per step; ``diagnostics.json["plugin"]`` at init and end): MSEs, KLs in
nats, ``alpha``, the warm-up factor, the valid-beat fraction, active units per block (Burda et al.
2016: latent dims whose posterior mean varies across records with variance > 0.01, per lead) and a
scale-free information proxy (``mi_*``, :func:`information_proxy`), the
post-clip gradient norms of the encoder and of the plugin (``gn_*``, previous step; the runner clips
the joint norm at 1.0), MMVM mixture responsibilities (12 x 12), the centred geometry of the
posterior means (D-034) and the peak GPU memory.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.objectives.masking import anchor_masked_forward
from src.objectives.model import encode_per_lead_tokens
from src.objectives.plugins import ObjectivePlugin

LOG2PI = math.log(2.0 * math.pi)
N_LEADS = 12
FS = 250

#: Names of the target algorithms; the name is a plugin kwarg, so changing the detector below
#: requires a new name and therefore a new config_sha.
TARGETS = ("median_beat_v1",)

# median_beat_v1 detector constants (samples at 250 Hz)
_SMOOTH = 10  # half-width of the moving-average integration of the derivative energy (84 ms window)
_REFRACTORY = 50  # half-width of the local-maximum window (200 ms: at most 300 bpm)
_THR_FRAC = 0.3  # a QRS candidate must exceed 0.3 x the 95th percentile of the integrated energy
_THR_Q = 0.95
_MAX_BEATS = 32
_MIN_BEATS = 3


# --------------------------------------------------------------------------
# Target: 12-lead median beat on common QRS fiducials
# --------------------------------------------------------------------------


@torch.no_grad()
def median_beats(
    x: torch.Tensor,
    pre: int = 62,
    post: int = 138,
    min_quality: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """``x [B, 12, T]`` -> ``(beats [B, 12, pre + post], valid [B] bool, info)``.

    ``median_beat_v1``. Fiducials: local maxima (>= 200 ms apart) of the lead-summed squared first
    difference, integrated over 84 ms, above 0.3 x its 95th percentile inside the record -- the QRS
    energy peak, common to all 12 leads so the median beats are simultaneous. The record's extent is
    where any lead is non-zero (the anchor zero-pads 7.3 s records symmetrically); the jumps at its
    edges are ignored and only windows fully inside it are used. ``beats`` is the per-sample median
    over at most 32 beats (0 where invalid). ``valid``: at least 3 beats and a mean correlation of the
    beats with their median (all leads flattened) >= ``min_quality``. ``info``: ``n_beats``,
    ``quality``, ``rr_s`` (median RR interval in seconds), each ``[B]``, and ``fiducials [B, 32]``
    (sample indices in time order, ``T`` where absent).
    """
    x = x.detach().float()
    b, c, t = x.shape
    dev = x.device
    ar = torch.arange(t, device=dev)
    nz = x.abs().amax(1) > 0  # [B, T]
    has = nz.any(1)
    first = nz.float().argmax(1)
    last = t - 1 - nz.flip(1).float().argmax(1)
    d = x[:, :, 1:] - x[:, :, :-1]
    e = F.pad((d * d).sum(1), (1, 0))  # e[t] = sum_l (x_l(t) - x_l(t-1))^2
    inside = (ar[None] > first[:, None] + 1) & (ar[None] < last[:, None] - 1)
    e = e * inside
    e = F.avg_pool1d(e[:, None], 2 * _SMOOTH + 1, stride=1, padding=_SMOOTH, count_include_pad=False)[:, 0]
    thr = _THR_FRAC * torch.nanquantile(torch.where(inside, e, torch.full_like(e, float("nan"))), _THR_Q, dim=1)
    mx = F.max_pool1d(e[:, None], 2 * _REFRACTORY + 1, stride=1, padding=_REFRACTORY)[:, 0]
    peak = (e >= mx) & (e > thr[:, None]) & (e > 0)
    peak = peak & ~F.pad(peak[:, :-1], (1, 0), value=False)  # one sample per plateau
    ok = peak & (ar[None] - pre >= first[:, None]) & (ar[None] + post - 1 <= last[:, None])
    pos = torch.where(ok, ar[None].expand(b, t), torch.full((b, t), t, device=dev, dtype=ar.dtype))
    pos = pos.sort(1).values[:, :_MAX_BEATS]  # [B, K] fiducials in time order, t = none
    vk = pos < t
    n = vk.sum(1)
    w = pre + post
    k = pos.shape[1]
    idx = (pos.clamp(max=t - 1)[:, :, None] + torch.arange(-pre, post, device=dev)[None, None]).clamp(0, t - 1)
    seg = torch.gather(x[:, :, None, :].expand(b, c, k, t), 3, idx[:, None].expand(b, c, k, w))  # [B, C, K, W]
    seg = torch.where(vk[:, None, :, None], seg, torch.full_like(seg, float("nan")))
    beats = torch.nanmedian(seg, dim=2).values  # [B, C, W]
    flat = seg.permute(0, 2, 1, 3).reshape(b, k, c * w)
    med = beats.reshape(b, 1, c * w)
    fc = flat - flat.mean(-1, keepdim=True)
    mc = med - med.mean(-1, keepdim=True)
    corr = (fc * mc).sum(-1) / (fc.norm(dim=-1) * mc.norm(dim=-1) + 1e-8)  # [B, K], nan for absent beats
    quality = torch.nanmean(corr, 1)
    rr = torch.where(vk[:, 1:] & vk[:, :-1], (pos[:, 1:] - pos[:, :-1]).float(), float("nan"))
    rr_s = torch.nanmedian(rr, 1).values / FS
    valid = has & (n >= _MIN_BEATS) & (torch.nan_to_num(quality, nan=-1.0) >= min_quality)
    beats = torch.where(valid[:, None, None], torch.nan_to_num(beats, nan=0.0), torch.zeros_like(beats))
    return beats, valid, {"n_beats": n, "quality": quality, "rr_s": rr_s, "fiducials": pos}


# --------------------------------------------------------------------------
# Gaussian KLs (float32)
# --------------------------------------------------------------------------


def kl_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """``KL(N(mu, diag e^logvar) || N(0, I))`` summed over the last dim (nats)."""
    mu, logvar = mu.float(), logvar.float()
    return 0.5 * (logvar.exp() + mu.pow(2) - 1.0 - logvar).sum(-1)


def kl_gauss(mu0: torch.Tensor, lv0: torch.Tensor, mu1: torch.Tensor, lv1: torch.Tensor) -> torch.Tensor:
    """``KL(N(mu0, e^lv0) || N(mu1, e^lv1))`` for diagonal Gaussians, summed over the last dim
    (the official MMVM ``calc_kl_divergence``)."""
    mu0, lv0, mu1, lv1 = mu0.float(), lv0.float(), mu1.float(), lv1.float()
    return 0.5 * ((lv0 - lv1).exp() + (mu0 - mu1).pow(2) / lv1.exp() - 1.0 + lv1 - lv0).sum(-1)


def _log_q_all(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """``log q_m(z_{l,k})`` for samples ``z [B, L, K, d]`` under every component ``m`` of
    ``(mu, logvar) [B, M, d]`` -> ``[B, L, K, M]``."""
    diff = z[:, :, :, None, :] - mu[:, None, None, :, :]
    return -0.5 * (diff.pow(2) * (-logvar).exp()[:, None, None] + logvar[:, None, None] + LOG2PI).sum(-1)


def mmvm_log_mixture(z: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, alpha: float) -> torch.Tensor:
    """``log h(z)`` with ``h = alpha N(0, I) + (1 - alpha) (1/M) sum_m q_m``; ``z [B, L, K, d]`` -> ``[B, L, K]``."""
    m = mu.shape[1]
    parts = []
    if alpha < 1.0:
        parts.append(_log_q_all(z, mu, logvar) + math.log((1.0 - alpha) / m))
    if alpha > 0.0:
        parts.append((-0.5 * (z.pow(2) + LOG2PI).sum(-1) + math.log(alpha))[..., None])
    return torch.logsumexp(torch.cat(parts, -1), -1)


def mmvm_kl_exact(
    mu: torch.Tensor,
    logvar: torch.Tensor,
    alpha: float,
    n_samples: int = 1,
    eps: torch.Tensor | None = None,
) -> torch.Tensor:
    """Monte-Carlo estimate of ``KL(q_l || h)`` per record and lead, ``[B, L]`` (nats).

    ``q_l = N(mu_l, diag e^logvar_l)`` (``mu, logvar [B, L, d]``) and the MMVM mixture prior
    ``h = alpha N(0, I) + (1 - alpha) (1/L) sum_m q_m`` of the same record (R2 section 3.5). Unbiased
    (``n_samples`` fresh reparameterised draws per lead, or ``eps [B, L, K, d]``); every draw satisfies
    ``log q_l(z) - log h(z) <= log(L / (1 - alpha))`` because ``h >= (1 - alpha) q_l / L``.
    """
    mu, logvar = mu.float(), logvar.float()
    b, l_, d = mu.shape
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if eps is None:
        eps = torch.randn(b, l_, int(n_samples), d, device=mu.device, dtype=mu.dtype)
    z = mu[:, :, None] + (0.5 * logvar).exp()[:, :, None] * eps  # [B, L, K, d]
    log_self = -0.5 * (eps.pow(2) + logvar[:, :, None] + LOG2PI).sum(-1)  # log q_l(z_l) exactly, [B, L, K]
    return (log_self - mmvm_log_mixture(z, mu, logvar, alpha)).mean(-1)


def mmvm_kl_jensen_bound(mu: torch.Tensor, logvar: torch.Tensor, alpha: float) -> torch.Tensor:
    """The official MMVM regulariser per view (``mv_mixedprior_vae.py``): the Jensen upper bound
    ``(1 - alpha) (1/L) sum_m KL(q_l || q_m) + alpha KL(q_l || N(0, I))`` of the exact KL, ``[B, L]``."""
    pair = kl_gauss(mu[:, :, None], logvar[:, :, None], mu[:, None], logvar[:, None])  # [B, L, M]
    return (1.0 - alpha) * pair.mean(-1) + alpha * kl_normal(mu, logvar)


def mixture_responsibilities(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """``r[l, m]`` = batch mean of ``softmax_m log q_m(mu_l)``: which leads' posteriors explain lead
    ``l``'s posterior mean (diagonal -> separable, uniform -> fully shared). ``[L, L]``."""
    lq = _log_q_all(mu.float()[:, :, None], mu.float(), logvar.float())[:, :, 0]  # [B, L, M]
    return torch.softmax(lq, -1).mean(0)


def active_units(mu: torch.Tensor, threshold: float = 0.01) -> torch.Tensor:
    """Active units per lead (Burda et al. 2016): dims whose posterior mean has variance >
    ``threshold`` across records. ``mu [N, L, d]`` -> ``[L]`` (float)."""
    if mu.shape[0] < 2:
        return torch.zeros(mu.shape[1], device=mu.device)
    return (mu.float().var(0) > threshold).float().sum(-1)


def information_proxy(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Gaussian-channel estimate of ``I(x; z)`` per lead (nats): ``sum_u 0.5 log(1 + Var_x mu_u /
    E_x sigma_u^2)``. Unlike :func:`active_units` it is invariant to rescaling a latent, which the
    mixture KL leaves free at ``alpha = 0`` (the shared block of ``vshare`` settles at a larger scale).
    ``mu, logvar [N, L, d]`` -> ``[L]``."""
    if mu.shape[0] < 2:
        return torch.zeros(mu.shape[1], device=mu.device)
    snr = mu.float().var(0) / logvar.float().exp().mean(0)
    return 0.5 * torch.log1p(snr).sum(-1)


# --------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------


class PosteriorHead(nn.Module):
    """``[LN(c_l); E_lead[l]] -> 512 -> (mu_s, mu_w, logvar_s, logvar_w)`` per lead (R2 3.2).

    The output layer is zero-initialised, so every posterior starts at ``N(0, I)`` (KL 0). Log-variances
    are ``lv_min + (lv_max - lv_min) * sigmoid(raw + log(-lv_min / lv_max))``: bounded to R2's
    ``[-8, 4]``, 0 at ``raw = 0``, and without the dead gradient of a hard clamp.
    """

    def __init__(self, embed_dim: int, d_shared: int, d_private: int, n_leads: int = N_LEADS,
                 lead_dim: int = 32, hidden: int = 512, lv_min: float = -8.0, lv_max: float = 4.0):
        super().__init__()
        if not lv_min < 0.0 < lv_max:
            raise ValueError("need logvar_min < 0 < logvar_max")
        self.norm = nn.LayerNorm(embed_dim)
        self.lead = nn.Embedding(n_leads, lead_dim)
        self.fc1 = nn.Linear(embed_dim + lead_dim, hidden)
        self.fc2 = nn.Linear(hidden, 2 * (d_shared + d_private))
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.d_shared, self.d_private = int(d_shared), int(d_private)
        self.lv_min, self.lv_max = float(lv_min), float(lv_max)
        self.lv_offset = math.log(-lv_min / lv_max)

    def logvar(self, raw: torch.Tensor) -> torch.Tensor:
        return self.lv_min + (self.lv_max - self.lv_min) * torch.sigmoid(raw + self.lv_offset)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = c.shape
        e = self.lead.weight[:n][None].expand(b, -1, -1)
        h = F.gelu(self.fc1(torch.cat([self.norm(c), e], -1)))
        ds, dw = self.d_shared, self.d_private
        mu_s, mu_w, raw_s, raw_w = self.fc2(h).split([ds, dw, ds, dw], -1)
        return mu_s, self.logvar(raw_s), mu_w, self.logvar(raw_w)


class BeatDecoder(nn.Module):
    """``[z_l; E_dec[l]] -> 512 -> 512 -> T_b``: a latent-only decoder given the lead identity
    (R2 rule R2). The output layer is zero-initialised (the prediction starts at 0)."""

    def __init__(self, in_dim: int, out_len: int, n_leads: int = N_LEADS, lead_dim: int = 16, hidden: int = 512):
        super().__init__()
        self.lead = nn.Embedding(n_leads, lead_dim)
        self.net = nn.Sequential(nn.Linear(in_dim + lead_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, out_len))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        b, n, _ = z.shape
        return self.net(torch.cat([z, self.lead.weight[:n][None].expand(b, -1, -1)], -1))


def reparameterise(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return mu + (0.5 * logvar).exp() * torch.randn_like(mu)


# --------------------------------------------------------------------------
# Plugins
# --------------------------------------------------------------------------


class _VariationalLeads(ObjectivePlugin):
    """Shared scaffold of ``vshare`` / ``vind``; subclasses define only the prior on ``s``."""

    prior = ""

    def __init__(
        self,
        cfg: Any,
        arch: dict,
        encoder: nn.Module,
        *,
        target: str = "median_beat_v1",
        beat_pre: int = 62,
        beat_post: int = 138,
        beat_min_quality: float = 0.5,
        rho_post: float = 0.5,
        d_shared: int = 32,
        d_private: int = 32,
        lead_embed_dim: int = 32,
        head_hidden: int = 512,
        dec_lead_dim: int = 16,
        dec_hidden: int = 512,
        logvar_min: float = -8.0,
        logvar_max: float = 4.0,
        lambda_lat: float = 0.25,
        sigma_x: float = 1.0,
        beta_shared: float = 0.01,
        beta_private: float = 0.01,
        free_bits_private: float = 2.0,
        kl_warmup: float = 0.1,
        stopgrad_shared: bool = True,
    ) -> None:
        super().__init__(cfg, arch, encoder)
        if target not in TARGETS:
            raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
        if not 0.0 <= float(rho_post) < 1.0:
            raise ValueError("rho_post must be in [0, 1)")
        if min(int(d_shared), int(d_private)) < 1 or sigma_x <= 0 or lambda_lat < 0:
            raise ValueError("need d_shared, d_private >= 1, sigma_x > 0, lambda_lat >= 0")
        if min(beta_shared, beta_private, free_bits_private) < 0 or not 0.0 <= kl_warmup <= 1.0:
            raise ValueError("betas and free bits must be >= 0 and kl_warmup in [0, 1]")
        if int(beat_pre) < 1 or int(beat_post) < 1:
            raise ValueError("beat_pre and beat_post must be >= 1")
        self.target = target
        self.beat_pre, self.beat_post, self.beat_min_quality = int(beat_pre), int(beat_post), float(beat_min_quality)
        self.t_beat = self.beat_pre + self.beat_post
        self.rho_post = float(rho_post)
        self.lambda_lat, self.sigma_x = float(lambda_lat), float(sigma_x)
        self.beta_shared, self.beta_private = float(beta_shared), float(beta_private)
        self.free_bits_private, self.kl_warmup = float(free_bits_private), float(kl_warmup)
        self.stopgrad_shared = bool(stopgrad_shared)
        self.posterior = PosteriorHead(int(arch["embed_dim"]), int(d_shared), int(d_private), N_LEADS,
                                       int(lead_embed_dim), int(head_hidden), float(logvar_min), float(logvar_max))
        self.dec_shared = BeatDecoder(int(d_shared), self.t_beat, N_LEADS, int(dec_lead_dim), int(dec_hidden))
        self.dec_full = BeatDecoder(int(d_shared) + int(d_private), self.t_beat, N_LEADS, int(dec_lead_dim),
                                    int(dec_hidden))
        self.register_buffer("optimizer_steps", torch.zeros((), dtype=torch.long))
        self._last_progress = 0.0
        self._gn: torch.Tensor | None = None  # post-clip grad norms of the previous step [enc, aux]

    # -- prior (subclasses) -------------------------------------------------
    def kl_shared(self, mu: torch.Tensor, logvar: torch.Tensor, progress: float) -> torch.Tensor:
        raise NotImplementedError

    def alpha(self, progress: float) -> float:
        """Weight of ``N(0, I)`` in the shared prior (1 = independent)."""
        return 1.0

    # -- loss ---------------------------------------------------------------
    def kl_warm(self, progress: float) -> float:
        return 1.0 if self.kl_warmup <= 0 else min(1.0, float(progress) / self.kl_warmup)

    def aux_loss(self, c: torch.Tensor, beats: torch.Tensor, valid: torch.Tensor,
                 progress: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """The variational term (float32; call outside autocast). ``c [B, 12, D]``, ``beats
        [B, 12, T_b]``, ``valid [B]`` -> ``(aux, detached components)``."""
        c = c.float()
        mu_s, lv_s, mu_w, lv_w = self.posterior(c)
        s = reparameterise(mu_s, lv_s)
        w = reparameterise(mu_w, lv_w)
        pred_s = self.dec_shared(s)
        pred_f = self.dec_full(torch.cat([s.detach() if self.stopgrad_shared else s, w], -1))
        v = valid.float()
        nv = v.sum().clamp_min(1.0)
        mse_s = ((pred_s - beats).pow(2).mean((1, 2)) * v).sum() / nv
        mse_f = ((pred_f - beats).pow(2).mean((1, 2)) * v).sum() / nv
        kl_s_l = (self.kl_shared(mu_s, lv_s, progress) * v[:, None]).sum(0) / nv  # [L]
        kl_w_l = (kl_normal(mu_w, lv_w) * v[:, None]).sum(0) / nv  # [L]
        warm = self.kl_warm(progress)
        kl_term = self.beta_shared * kl_s_l.mean() + self.beta_private * kl_w_l.clamp_min(self.free_bits_private).mean()
        aux = (mse_s + mse_f) / self.sigma_x ** 2 + warm * kl_term
        with torch.no_grad():
            vb = valid.bool()
            comps = {
                "mse_s": mse_s.detach(), "mse_f": mse_f.detach(),
                "kl_s": kl_s_l.detach().mean(), "kl_w": kl_w_l.detach().mean(),
                "au_s": active_units(mu_s.detach()[vb]).mean(), "au_w": active_units(mu_w.detach()[vb]).mean(),
                "mi_s": information_proxy(mu_s.detach()[vb], lv_s.detach()[vb]).mean(),
                "mi_w": information_proxy(mu_w.detach()[vb], lv_w.detach()[vb]).mean(),
                "lv_s": lv_s.detach().mean(), "lv_w": lv_w.detach().mean(),
                "valid_frac": v.mean(),
            }
        return aux, comps

    def step(self, encoder, x, beta, generator, *, rows=None, targets=None, progress=0.0):
        self._last_progress = float(progress)
        out = anchor_masked_forward(encoder, x, self.mask_ratio)
        l_mae = out["loss"]
        c = encode_per_lead_tokens(encoder, x, self.rho_post).tokens[:, :, 0]
        with torch.autocast(device_type=x.device.type, enabled=False):
            beats, valid, _ = median_beats(x, self.beat_pre, self.beat_post, self.beat_min_quality)
            aux, comps = self.aux_loss(c.float(), beats, valid, progress)
            weighted = self.lambda_lat * aux
        loss = l_mae + weighted
        names = ["recon", "align", *comps]
        vals = [l_mae.detach().float(), weighted.detach(), *[t.float() for t in comps.values()]]
        if self._gn is not None:
            names += ["gn_enc", "gn_aux"]
            vals += [self._gn[0], self._gn[1]]
        logged = dict(zip(names, torch.stack(vals).tolist()))  # one device sync
        logged.update(alpha=self.alpha(progress), kl_warm=self.kl_warm(progress))
        return loss, logged

    def after_optimizer_step(self, encoder, *, step, progress):
        self.optimizer_steps += 1
        with torch.no_grad():
            norms = []
            for params in (encoder.parameters(), self.parameters()):
                g = [p.grad for p in params if p.grad is not None]
                norms.append(torch.linalg.vector_norm(torch.stack(torch._foreach_norm(g))).float() if g
                             else torch.zeros((), device=self.optimizer_steps.device))
            self._gn = torch.stack(norms).to(self.optimizer_steps.device)

    # -- diagnostics --------------------------------------------------------
    @torch.no_grad()
    def posterior_stats(self, c: torch.Tensor, beats: torch.Tensor, valid: torch.Tensor) -> dict[str, Any]:
        """Deterministic read-out (posterior means) on valid records of one batch."""
        from src.objectives.pretrain import centred_geometry

        vb = valid.bool()
        if int(vb.sum()) < 2:
            return {"n_valid": int(vb.sum())}
        mu_s, lv_s, mu_w, lv_w = (t[vb] for t in self.posterior(c.float()))
        bt = beats[vb]
        pred_s = self.dec_shared(mu_s)
        pred_f = self.dec_full(torch.cat([mu_s, mu_w], -1))
        au_s, au_w = active_units(mu_s), active_units(mu_w)
        resp = mixture_responsibilities(mu_s, lv_s)
        g = torch.Generator(device=c.device).manual_seed(0)
        eps = torch.randn(*mu_s.shape[:2], 16, mu_s.shape[-1], device=c.device, generator=g)
        return {
            "n_valid": int(vb.sum()),
            "mse_s_at_mean": float((pred_s - bt).pow(2).mean()),
            "mse_f_at_mean": float((pred_f - bt).pow(2).mean()),
            "mse_zero": float(bt.pow(2).mean()),
            "mse_lead_mean_beat": float((bt - bt.mean(0, keepdim=True)).pow(2).mean()),
            "kl_s_normal_per_lead": kl_normal(mu_s, lv_s).mean(0).tolist(),
            "kl_s_mixture_alpha0_per_lead": mmvm_kl_exact(mu_s, lv_s, 0.0, eps=eps).mean(0).tolist(),
            "kl_s_prior_per_lead": self.kl_shared(mu_s, lv_s, self._last_progress).mean(0).tolist(),
            "kl_w_normal_per_lead": kl_normal(mu_w, lv_w).mean(0).tolist(),
            "active_units_s_per_lead": au_s.tolist(), "active_units_w_per_lead": au_w.tolist(),
            "active_units_s_mean": float(au_s.mean()), "active_units_w_mean": float(au_w.mean()),
            "info_proxy_s_per_lead": information_proxy(mu_s, lv_s).tolist(),
            "info_proxy_w_per_lead": information_proxy(mu_w, lv_w).tolist(),
            "info_proxy_s_mean": float(information_proxy(mu_s, lv_s).mean()),
            "info_proxy_w_mean": float(information_proxy(mu_w, lv_w).mean()),
            "logvar_s_mean": float(lv_s.mean()), "logvar_w_mean": float(lv_w.mean()),
            "self_responsibility_s": float(resp.diagonal().mean()),
            "responsibility_matrix_s": resp.tolist(),
            "centred_mu_s": centred_geometry(mu_s), "centred_mu_w": centred_geometry(mu_w),
        }

    @torch.no_grad()
    def diagnostics(self, encoder, x):
        dev = x.device
        out: dict[str, Any] = {
            "arm_prior": self.prior, "optimizer_steps": int(self.optimizer_steps),
            "progress": self._last_progress, "alpha": self.alpha(self._last_progress),
            "d_shared": self.posterior.d_shared, "d_private": self.posterior.d_private, "t_beat": self.t_beat,
        }
        with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
            torch.manual_seed(0)
            beats, valid, info = median_beats(x, self.beat_pre, self.beat_post, self.beat_min_quality)
            out.update(valid_frac=float(valid.float().mean()), n_beats_mean=float(info["n_beats"].float().mean()),
                       beat_quality_median=float(torch.nanmedian(info["quality"])))
            for tag, rho in (("rho0", 0.0), ("rho_post", self.rho_post)):
                c = torch.cat([encode_per_lead_tokens(encoder, x[i:i + 50], rho).tokens[:, :, 0].float()
                               for i in range(0, x.shape[0], 50)])
                out[tag] = self.posterior_stats(c, beats, valid)
        if dev.type == "cuda":
            out["peak_mem_allocated_gb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
            out["peak_mem_reserved_gb"] = torch.cuda.max_memory_reserved(dev) / 2 ** 30
        return out


class SharedPrivateMMVM(_VariationalLeads):
    """Arm ``vshare``: the shared block's prior is MMVM's mixture of the record's 12 unimodal
    posteriors plus ``alpha N(0, I)`` (exact MC KL), ``alpha`` annealed 1 -> ``alpha_final``
    linearly over the first ``alpha_anneal`` of training."""

    prior = "mmvm_mixture"

    def __init__(self, cfg, arch, encoder, *, alpha_final: float = 0.0, alpha_anneal: float = 0.5,
                 kl_samples: int = 4, **kwargs: Any) -> None:
        super().__init__(cfg, arch, encoder, **kwargs)
        if not 0.0 <= alpha_final < 1.0 or not 0.0 <= alpha_anneal <= 1.0 or int(kl_samples) < 1:
            raise ValueError("need 0 <= alpha_final < 1, 0 <= alpha_anneal <= 1, kl_samples >= 1")
        self.alpha_final, self.alpha_anneal, self.kl_samples = float(alpha_final), float(alpha_anneal), int(kl_samples)

    def alpha(self, progress: float) -> float:
        if self.alpha_anneal <= 0:
            return self.alpha_final
        f = min(1.0, max(0.0, float(progress)) / self.alpha_anneal)
        return 1.0 + (self.alpha_final - 1.0) * f

    def kl_shared(self, mu, logvar, progress):
        a = self.alpha(progress)
        if a >= 1.0:
            return kl_normal(mu, logvar)  # the mixture is N(0, I): use the closed form
        return mmvm_kl_exact(mu, logvar, a, n_samples=self.kl_samples)


class IndependentLeadVAE(_VariationalLeads):
    """Arm ``vind`` (R2's mandatory control): ``s_l ~ N(0, I)`` independently per lead -- ``vshare``
    at ``alpha = 1``, same parameters and losses, no cross-lead coupling anywhere."""

    prior = "independent_normal"

    def kl_shared(self, mu, logvar, progress):
        return kl_normal(mu, logvar)


__all__ = [
    "IndependentLeadVAE", "SharedPrivateMMVM", "PosteriorHead", "BeatDecoder", "median_beats",
    "kl_normal", "kl_gauss", "mmvm_kl_exact", "mmvm_kl_jensen_bound", "mmvm_log_mixture",
    "mixture_responsibilities", "active_units", "information_proxy",
]
